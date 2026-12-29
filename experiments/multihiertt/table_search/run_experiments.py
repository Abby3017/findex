"""Runs every idea alone, then combines the ones that help.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_experiments \
        --cache_dir=/path/to/scratch --output=results.md

Only development questions are used.
"""

import argparse
import concurrent.futures
import dataclasses
import pathlib

from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pipeline

_DATASETS = ("multiheirtt", "convfinqa")
# An idea is kept if it gains this much on average over both datasets and
# loses no more than this on either one.
_MIN_GAIN = 0.003
_MAX_LOSS = 0.005

# Filled once per worker process, which serves a single dataset.
_WORKER_STATE: dict[str, object] = {}


@dataclasses.dataclass(frozen=True)
class Outcome:
    """Result and size of one setup on one dataset."""

    result: evaluation.Result
    pieces_per_passage: float


def _start_worker(name: str, cache_dir: pathlib.Path) -> None:
    data = evaluation.load_dev_set(name)
    _WORKER_STATE["data"] = data
    _WORKER_STATE["search"] = pipeline.TableSearch(data, cache_dir)


def _run_config(config: pipeline.SearchConfig) -> Outcome:
    data, search = _WORKER_STATE["data"], _WORKER_STATE["search"]
    result = evaluation.evaluate(data, search.search(config))
    return Outcome(result, search.pieces_per_passage(config))


class ExperimentRunner:
    """Runs setups on both datasets at once and writes result rows."""

    def __init__(self, cache_dir: pathlib.Path, output: pathlib.Path) -> None:
        self._workers = [
            concurrent.futures.ProcessPoolExecutor(
                max_workers=1,
                initializer=_start_worker,
                initargs=(name, cache_dir),
            )
            for name in _DATASETS
        ]
        self._output = output
        self._finished: dict[pipeline.SearchConfig, list[Outcome]] = {}
        self._output.write_text("", encoding="utf-8")

    def write(self, line: str) -> None:
        """Prints a line and appends it to the output file."""
        print(line, flush=True)
        with self._output.open("a", encoding="utf-8") as output:
            output.write(line + "\n")

    def start_table(self, title: str) -> None:
        """Writes a heading and the head of a result table."""
        self.write(f"\n### {title}\n")
        self.write(
            "| Idea | Setup | MultiHiertt nDCG@10 | difference [95%] | "
            "recall@100 | ConvFinQA nDCG@10 | difference [95%] | "
            "recall@100 | pieces per passage |"
        )
        self.write("|---|---|---:|---|---:|---:|---|---:|---:|")

    def run(self, config: pipeline.SearchConfig) -> list[Outcome]:
        """Returns the outcomes for both datasets."""
        if config not in self._finished:
            jobs = [w.submit(_run_config, config) for w in self._workers]
            self._finished[config] = [job.result() for job in jobs]
        return self._finished[config]

    def report(
        self,
        idea: str,
        name: str,
        config: pipeline.SearchConfig,
        base: pipeline.SearchConfig,
    ) -> list[float]:
        """Writes one row and returns the nDCG gain over `base`."""
        cells, gains = [], []
        outcomes = self.run(config)
        for outcome, before in zip(outcomes, self.run(base)):
            gain = outcome.result.ndcg - before.result.ndcg
            low, high = evaluation.difference_range(
                outcome.result, before.result
            )
            gains.append(gain)
            cells += [
                f"{outcome.result.ndcg:.3f}",
                f"{gain:+.3f} [{low:+.3f}, {high:+.3f}]",
                f"{outcome.result.recall:.3f}",
            ]
        sizes = " / ".join(f"{o.pieces_per_passage:.0f}" for o in outcomes)
        self.write(f"| {idea} | {name} | {' | '.join(cells)} | {sizes} |")
        return gains


def _is_kept(gains: list[float]) -> bool:
    return sum(gains) / len(gains) >= _MIN_GAIN and min(gains) >= -_MAX_LOSS


def run_all(runner: ExperimentRunner) -> None:
    """Runs the clean-up, the single ideas and the combinations."""
    plan = experiment_plan
    runner.start_table("Idea 1, against the starting setup")
    runner.report("", "starting setup", plan.START, plan.START)
    runner.report("1", "text and numbers cleaned", plan.CLEANED, plan.START)

    runner.start_table("Ideas 2 to 5 alone, against the cleaned setup")
    best_versions = {}
    for experiment in plan.SINGLE_EXPERIMENTS:
        config = experiment.apply(plan.CLEANED)
        gains = runner.report(
            experiment.idea, experiment.name, config, plan.CLEANED
        )
        mean_gain = sum(gains) / len(gains)
        best = best_versions.get(experiment.idea)
        if best is None or mean_gain > best[0]:
            best_versions[experiment.idea] = (mean_gain, gains, experiment)

    runner.start_table("Best version of each idea, added one by one")
    config, kept = plan.CLEANED, []
    for _, _, experiment in sorted(
        best_versions.values(), key=lambda item: -item[0]
    ):
        candidate = experiment.apply(config)
        gains = runner.report(
            experiment.idea, f"+ {experiment.name}", candidate, config
        )
        if _is_kept(gains):
            config = candidate
            kept.append(experiment)
    names = "; ".join(f"{e.idea}: {e.name}" for e in kept) or "nothing"
    runner.write(f"\nKept: {names}")

    runner.start_table("The combination, and what each kept idea adds to it")
    runner.report("", "combination", config, plan.CLEANED)
    for left_out in kept:
        smaller = plan.CLEANED
        for experiment in kept:
            if experiment is not left_out:
                smaller = experiment.apply(smaller)
        runner.report(
            left_out.idea, f"without: {left_out.name}", smaller, config
        )


def main() -> None:
    """Reads the command line and runs all experiments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    run_all(ExperimentRunner(args.cache_dir, args.output))


if __name__ == "__main__":
    main()
