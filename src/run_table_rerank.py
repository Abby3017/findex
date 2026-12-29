"""Reranks the table search results with BGE or Qwen3 and measures the cost.

Takes the 100 best passages of the frozen table search for every question,
scores them with a reranker, and compares the reranker alone with mixes of
both scores. Every finished question is saved, so a stopped run continues
where it was. See section 7f to 7h of docs/colab_runner.md.

Usage from the repository root:
    python -m src.run_table_rerank --model=bge --device=cuda --fp16 \
        --artifacts_root=/content/drive/MyDrive/findex_runs
    python -m src.run_table_rerank --report_only \
        --artifacts_root=~/Downloads/findex_runs
"""

import argparse
import csv
import dataclasses
import json
import pathlib
import platform
import statistics
import subprocess
import time
from collections.abc import Callable

import numpy as np
import torch
import transformers

from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pipeline
from src import resource_usage
from src.retrieval import qwen_reranker
from src.retrieval import reranking

_POOL_SIZE = 100
_MAX_LENGTH = 2048
_DEFAULT_BATCH_SIZE = 4
_OUTPUT_DIR = pathlib.Path("results") / "table_rerank"
_MODELS = {
    "bge": "BAAI/bge-reranker-v2-m3",
    "qwen": "Qwen/Qwen3-Reranker-0.6B",
}
# The mix is chosen on these. The other two are only read with that choice.
_DEV_DATASETS = ("convfinqa", "multiheirtt")
_CHECK_DATASETS = ("finqa", "tatqa")
_DATASETS = _DEV_DATASETS + _CHECK_DATASETS
# Share of the reranker in the final score. The rest is the search score.
_RERANKER_SHARES = {
    "half reranker, half search": 0.5,
    "90% reranker, 10% search": 0.9,
    "reranker alone": 1.0,
}


@dataclasses.dataclass(frozen=True)
class Pool:
    """The best passages of the search for one question, best first."""

    question_id: str
    question: str
    passage_ids: list[str]
    search_scores: list[float]


@dataclasses.dataclass(frozen=True)
class RerankRecord:
    """Reranker scores and cost of one question.

    Attributes:
        question_id: The question.
        scores: One score per passage, in the order of the pool.
        seconds: Time to score all passages.
        tokens: Input tokens after cutting.
        cut_passages: Passages longer than the input limit.
    """

    question_id: str
    scores: list[float]
    seconds: float
    tokens: int
    cut_passages: int


class Reranker:
    """One of the two models behind the same call, with token counts."""

    def __init__(self, name: str, device: str, fp16: bool, batch_size: int):
        """Loads the model called `name` in `_MODELS`."""
        model_name = _MODELS[name]
        if name == "qwen":
            self._model = qwen_reranker.QwenReranker(
                model_name, _MAX_LENGTH, device, batch_size, fp16
            )
            self._count = lambda question, text: len(
                self._model.encode_pair(question, text)
            )
        else:
            self._model = reranking.CrossEncoderReranker(
                model_name=model_name,
                max_length=_MAX_LENGTH,
                device=device,
                batch_size=batch_size,
                fp16=fp16,
            )
            self._count = self._count_bge_tokens

    def _count_bge_tokens(self, question: str, text: str) -> int:
        tokenizer = self._model.model.tokenizer
        encoded = tokenizer(
            question, text, truncation=True, max_length=_MAX_LENGTH
        )
        return len(encoded["input_ids"])

    def score(self, pool: Pool, texts: list[str]) -> RerankRecord:
        """Scores the passages of one question.

        If the GPU runs out of memory the batch size is halved for the rest
        of the run.
        """
        lengths = [self._count(pool.question, text) for text in texts]
        while True:
            start = time.perf_counter()
            try:
                scores = self._model.score_candidates(pool.question, texts)
                break
            except torch.cuda.OutOfMemoryError:
                if self._model.batch_size == 1:
                    raise
            torch.cuda.empty_cache()
            self._model.batch_size //= 2
            print(f"Out of memory: batch size {self._model.batch_size}")
        return RerankRecord(
            question_id=pool.question_id,
            scores=[float(score) for score in scores],
            seconds=time.perf_counter() - start,
            tokens=sum(lengths),
            cut_passages=sum(length >= _MAX_LENGTH for length in lengths),
        )


def _read_json_lines(path: pathlib.Path) -> list[dict]:
    """Reads a JSON lines file and skips a last line that was cut off."""
    records = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def _append_json_line(path: pathlib.Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Starting on a new line keeps a cut-off record from spoiling this one.
    with path.open("a", encoding="utf-8") as output:
        output.write("\n" + json.dumps(record))


def _load_dataset(
    name: str, data_dir: pathlib.Path
) -> evaluation.EvaluationSet:
    if name in _DEV_DATASETS:
        return evaluation.load_dev_set(name)
    return evaluation.load_check_set(name, data_dir)


def load_records(
    output: pathlib.Path, model: str, dataset: str
) -> dict[str, RerankRecord]:
    """Returns the finished questions of a model on a dataset."""
    lines = _read_json_lines(output / "scores" / f"{model}_{dataset}.jsonl")
    records = [RerankRecord(**line) for line in lines]
    return {record.question_id: record for record in records}


def load_pools(output: pathlib.Path, dataset: str) -> list[Pool]:
    """Returns the saved search results of a dataset, if there are any."""
    path = output / "pools" / f"{dataset}.jsonl"
    return [Pool(**line) for line in _read_json_lines(path)]


def build_pools(
    data: evaluation.EvaluationSet, output: pathlib.Path
) -> list[Pool]:
    """Runs the frozen table search once and saves the best passages."""
    pools = load_pools(output, data.name)
    if len(pools) == len(data.questions):
        return pools
    with resource_usage.UsageMeter() as meter:
        search = pipeline.TableSearch(data, output / "cache")
        scores = search.search(experiment_plan.FINAL)
    order = np.argsort(-scores, axis=1, kind="stable")[:, :_POOL_SIZE]
    pools = [
        Pool(
            question_id=question_id,
            question=question,
            passage_ids=[data.passage_ids[p] for p in best],
            search_scores=[float(row[p]) for p in best],
        )
        for question_id, question, row, best in zip(
            data.question_ids, data.questions, scores, order
        )
    ]
    path = output / "pools" / f"{data.name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(dataclasses.asdict(pool)) for pool in pools]
    path.write_text("\n".join(lines), encoding="utf-8")
    _append_json_line(
        output / "sessions.jsonl",
        {
            "step": "search",
            "dataset": data.name,
            "questions": len(pools),
            "passages": len(data.texts),
            **dataclasses.asdict(meter.usage),
        },
    )
    return pools


def rerank_dataset(
    data: evaluation.EvaluationSet,
    model: str,
    reranker: Reranker,
    output: pathlib.Path,
    limit: int | None,
    time_left: Callable[[], float],
) -> bool:
    """Scores all questions that are not finished yet.

    Args:
        data: The questions and passages.
        model: Key of the model in `_MODELS`.
        reranker: The loaded model.
        output: Result folder.
        limit: Only the first questions, for a quick check.
        time_left: Returns the seconds left before the run must stop.

    Returns:
        False if the run stopped because time was up.
    """
    texts = dict(zip(data.passage_ids, data.texts))
    finished = load_records(output, model, data.name)
    todo = [
        pool
        for pool in build_pools(data, output)[:limit]
        if pool.question_id not in finished
    ]
    path = output / "scores" / f"{model}_{data.name}.jsonl"
    done = 0
    with resource_usage.UsageMeter() as meter:
        for pool in todo:
            if time_left() <= 0:
                break
            record = reranker.score(pool, [texts[p] for p in pool.passage_ids])
            _append_json_line(path, dataclasses.asdict(record))
            done += 1
            if done % 10 == 0 or done == len(todo):
                pace = record.seconds
                print(
                    f"{model} {data.name}: {len(finished) + done} questions, "
                    f"last one {pace:.1f}s",
                    flush=True,
                )
    if done:
        _append_json_line(
            output / "sessions.jsonl",
            {
                "step": "rerank",
                "model": model,
                "dataset": data.name,
                "questions": done,
                **dataclasses.asdict(meter.usage),
            },
        )
    return done == len(todo)


def _scale(values: list[float]) -> np.ndarray:
    """Scales scores to 0..1."""
    array = np.array(values)
    return (array - array.min()) / max(array.max() - array.min(), 1e-9)


def mix_scores(
    pool: Pool, record: RerankRecord, reranker_share: float
) -> np.ndarray:
    """Mixes the scaled reranker and search scores of one question."""
    return reranker_share * _scale(record.scores) + (
        1 - reranker_share
    ) * _scale(pool.search_scores)


def _ndcg_and_rank(
    ranked: list[str], correct: set[str]
) -> tuple[float, int | None]:
    """Returns nDCG@10 and the rank of the first correct passage."""
    ranks = [i for i, passage in enumerate(ranked, 1) if passage in correct]
    gain = sum(1 / np.log2(rank + 1) for rank in ranks if rank <= 10)
    best = sum(1 / np.log2(i + 1) for i in range(1, min(10, len(correct)) + 1))
    return float(gain / best), ranks[0] if ranks else None


@dataclasses.dataclass(frozen=True)
class Comparison:
    """nDCG@10 per question for the search and every mix."""

    question_ids: list[str]
    ndcg: dict[str, np.ndarray]
    first_ranks: dict[str, list[int | None]]


def compare(
    labels: dict[str, set[str]],
    pools: list[Pool],
    records: dict[str, RerankRecord],
) -> Comparison:
    """Scores the search and all mixes on the finished questions."""
    finished = [pool for pool in pools if pool.question_id in records]
    ndcg, first_ranks = {}, {}
    for name, share in {"search only": 0.0, **_RERANKER_SHARES}.items():
        values, ranks = [], []
        for pool in finished:
            mixed = mix_scores(pool, records[pool.question_id], share)
            order = np.argsort(-mixed, kind="stable")
            value, rank = _ndcg_and_rank(
                [pool.passage_ids[i] for i in order], labels[pool.question_id]
            )
            values.append(value)
            ranks.append(rank)
        ndcg[name] = np.array(values)
        first_ranks[name] = ranks
    return Comparison([p.question_id for p in finished], ndcg, first_ranks)


def _bootstrap_range(gains: np.ndarray) -> tuple[float, float]:
    samples = np.random.default_rng(0).choice(gains, (2000, len(gains)))
    low, high = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def _score_rows(dataset: str, model: str, result: Comparison) -> list[str]:
    rows = []
    base = result.ndcg["search only"]
    for name, values in result.ndcg.items():
        low, high = _bootstrap_range(values - base)
        ranks = result.first_ranks[name]
        first = np.mean([rank == 1 for rank in ranks])
        in_ten = np.mean([rank is not None and rank <= 10 for rank in ranks])
        rows.append(
            f"| {dataset} | {model} | {len(values)} | {name} "
            f"| {values.mean():.3f} | {(values - base).mean():+.3f} "
            f"[{low:+.3f}, {high:+.3f}] | {first:.0%} | {in_ten:.0%} |"
        )
    return rows


def _choose_mix(results: dict[tuple[str, str], Comparison], model: str) -> str:
    """Returns the mix with the best average on the development datasets."""
    development = [
        results[model, name]
        for name in _DEV_DATASETS
        if (model, name) in results
    ]
    if len(development) < len(_DEV_DATASETS):
        return ""
    names = development[0].ndcg
    return max(
        names,
        key=lambda name: np.mean([r.ndcg[name].mean() for r in development]),
    )


def _average(sessions: list[dict], field: str) -> str:
    """Averages a measurement over sessions, weighted by their time."""
    known = [s for s in sessions if s.get(field) is not None]
    if not known:
        return "not measured"
    seconds = sum(s["seconds"] for s in known)
    return f"{sum(s[field] * s['seconds'] for s in known) / seconds:.0f}"


def _peak(sessions: list[dict], field: str) -> str:
    known = [s[field] for s in sessions if s.get(field) is not None]
    return f"{max(known):.1f}" if known else "not measured"


def _cost_row(
    model: str,
    dataset: str,
    records: dict[str, RerankRecord],
    sessions: list[dict],
    question_count: int,
) -> str:
    """Returns one row of the resource table.

    Args:
        model: Key of the model in `_MODELS`.
        dataset: The dataset name.
        records: The finished questions.
        sessions: All lines of sessions.jsonl.
        question_count: All questions of the dataset, for the projection.
    """
    seconds = [record.seconds for record in records.values()]
    pairs = sum(len(record.scores) for record in records.values())
    tokens = sum(record.tokens for record in records.values())
    cut = sum(record.cut_passages for record in records.values())
    used = [
        s
        for s in sessions
        if s.get("model") == model and s.get("dataset") == dataset
    ]
    energy = [s["energy_wh"] for s in used if s.get("energy_wh") is not None]
    questions = sum(s["questions"] for s in used if s.get("energy_wh"))
    per_thousand = (
        f"{1000 * sum(energy) / questions:.0f}" if questions else "not measured"
    )
    return (
        f"| {model} | {dataset} | {len(records)} of {question_count} "
        f"| {sum(seconds) / 60:.1f} "
        f"| {statistics.mean(seconds) * question_count / 60:.0f} "
        f"| {statistics.mean(seconds):.2f} "
        f"| {np.percentile(seconds, 50):.2f} "
        f"| {np.percentile(seconds, 95):.2f} | {pairs / sum(seconds):.0f} "
        f"| {tokens / sum(seconds):,.0f} | {cut / pairs:.1%} "
        f"| {_peak(used, 'gpu_memory_gb')} | {_peak(used, 'cpu_memory_gb')} "
        f"| {_average(used, 'gpu_load_percent')} "
        f"| {_average(used, 'gpu_power_watts')} | {per_thousand} |"
    )


def _write_questions(
    path: pathlib.Path, results: dict[tuple[str, str], Comparison]
) -> None:
    """Writes one line per question with its rank before and after."""
    names = ["search only", *_RERANKER_SHARES]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            ["model", "dataset", "question_id"]
            + [f"nDCG@10, {name}" for name in names]
            + [f"first correct rank, {name}" for name in names]
        )
        for (model, dataset), result in results.items():
            for index, question_id in enumerate(result.question_ids):
                writer.writerow(
                    [model, dataset, question_id]
                    + [f"{result.ndcg[n][index]:.4f}" for n in names]
                    + [result.first_ranks[n][index] for n in names]
                )


def write_report(output: pathlib.Path, data_dir: pathlib.Path) -> None:
    """Writes report.md and per_query.csv from the saved scores."""
    sessions = _read_json_lines(output / "sessions.jsonl")
    results, score_rows, cost_rows = {}, [], []
    for dataset in _DATASETS:
        pools = load_pools(output, dataset)
        labels = _load_dataset(dataset, data_dir).labels if pools else {}
        for model in _MODELS:
            records = load_records(output, model, dataset)
            if not records:
                continue
            results[model, dataset] = compare(labels, pools, records)
            score_rows += _score_rows(dataset, model, results[model, dataset])
            cost_rows.append(
                _cost_row(model, dataset, records, sessions, len(pools))
            )
    lines = [
        "# Reranking the table search",
        "",
        f"The {_POOL_SIZE} best passages of the frozen table search, scored "
        f"again by each model with up to {_MAX_LENGTH} tokens.",
        "",
        "## Scores",
        "",
        "| Dataset | Model | Questions | Setup | nDCG@10 "
        "| against search [95%] | correct first | correct in top 10 |",
        "|---|---|---:|---|---:|---|---:|---:|",
        *score_rows,
        "",
        "## Mix chosen on ConvFinQA and MultiHiertt",
        "",
    ]
    for model in _MODELS:
        chosen = _choose_mix(results, model)
        lines.append(f"- {model}: {chosen or 'needs both datasets first'}")
        for dataset in _CHECK_DATASETS:
            if chosen and (model, dataset) in results:
                value = results[model, dataset].ndcg[chosen].mean()
                lines.append(f"  - {dataset}: {value:.3f}")
    lines += [
        "",
        "## Time and resources of the rerankers",
        "",
        "Seconds are per question, for all its passages. Loading the model is "
        "not included, see below.",
        "",
        "| Model | Dataset | Questions | minutes | minutes for all | s mean "
        "| s median "
        "| s 95th percentile | passages/s | tokens/s | passages cut "
        "| GPU memory GB | main memory GB | GPU load % | GPU watts "
        "| Wh per 1,000 questions |",
        "|---|---|" + "---:|" * 14,
        *cost_rows,
        "",
        "## Time and resources of the other steps",
        "",
        "| Step | Dataset or model | Questions | Passages | seconds "
        "| main memory GB |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for session in sessions:
        if session["step"] in ("search", "load model"):
            lines.append(
                f"| {session['step']} "
                f"| {session.get('model') or session['dataset']} "
                f"| {session.get('questions', '')} "
                f"| {session.get('passages', '')} "
                f"| {session['seconds']:.0f} "
                f"| {session['cpu_memory_gb']:.1f} |"
            )
    (output / "report.md").write_text("\n".join(lines) + "\n", "utf-8")
    _write_questions(output / "per_query.csv", results)


def _write_environment(output: pathlib.Path, args: argparse.Namespace) -> None:
    """Adds the machine, versions and settings of this run to env.jsonl."""
    has_gpu = torch.cuda.is_available()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    _append_json_line(
        output / "env.jsonl",
        {
            "started": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "model": _MODELS[args.model],
            "gpu": torch.cuda.get_device_name(0) if has_gpu else None,
            "gpu_memory_gb": (
                torch.cuda.get_device_properties(0).total_memory / 1e9
                if has_gpu
                else None
            ),
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "commit": commit,
            "fp16": args.fp16,
            "batch_size": args.batch_size,
            "max_length": _MAX_LENGTH,
            "pool_size": _POOL_SIZE,
        },
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts_root", type=pathlib.Path, required=True)
    parser.add_argument(
        "--data_dir", type=pathlib.Path, default=pathlib.Path("data")
    )
    parser.add_argument("--model", choices=tuple(_MODELS))
    parser.add_argument(
        "--datasets", nargs="+", choices=_DATASETS, default=list(_DATASETS)
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--batch_size", type=int, default=_DEFAULT_BATCH_SIZE)
    parser.add_argument("--max_minutes", type=float, default=55.0)
    parser.add_argument(
        "--limit", type=int, help="only the first questions of each dataset"
    )
    parser.add_argument("--report_only", action="store_true")
    args = parser.parse_args()
    if not args.report_only and not args.model:
        parser.error("--model is needed unless --report_only is given")
    return args


def main() -> None:
    """Runs the reranker on the chosen datasets and writes the report."""
    args = _parse_args()
    output = args.artifacts_root.expanduser() / _OUTPUT_DIR
    output.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        end = time.monotonic() + 60 * args.max_minutes
        _write_environment(output, args)
        with resource_usage.UsageMeter() as meter:
            reranker = Reranker(
                args.model, args.device, args.fp16, args.batch_size
            )
        _append_json_line(
            output / "sessions.jsonl",
            {
                "step": "load model",
                "model": args.model,
                **dataclasses.asdict(meter.usage),
            },
        )
        for name in args.datasets:
            finished = rerank_dataset(
                _load_dataset(name, args.data_dir),
                args.model,
                reranker,
                output,
                args.limit,
                lambda: end - time.monotonic(),
            )
            if not finished:
                print("STOPPED: time is up. Run the same cell again.")
                break
        else:
            print("DONE: all chosen datasets are finished.")
    write_report(output, args.data_dir)
    print((output / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
