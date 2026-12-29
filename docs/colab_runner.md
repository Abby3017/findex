# Running the long-context benchmark on Colab (results saved to Google Drive)

Runs `BAAI/bge-m3` @ 2048 (embedder) and `BAAI/bge-reranker-v2-m3` @ 2048
(reranker) against the 512-token baselines on **all 7 datasets**, on a free
Colab T4. Everything expensive is written to Drive as it goes, so a cut session
loses at most one partly finished batch.

The whole experiment is one CLI: `src/run_long_context_benchmark.py`. The
notebook only prepares the environment and calls it — **no experiment logic
lives in the notebook**, so any result can be reproduced locally with the same
command and `--device mps`.

| ID | Model | Window | Role |
|---|---|---:|---|
| D0 | bge-base-en-v1.5 | 512 | baseline |
| D1 | bge-m3 | 512 | model effect |
| D2 | bge-m3 | 2048 | context effect |
| R0 | none | — | first stage only |
| R1 / R2 | bge-reranker-base (plain / MaxP 448/224) | 512 | current reranker / long-doc workaround |
| R3 | bge-reranker-v2-m3 | 512 | model effect |
| R4 | bge-reranker-v2-m3 | 2048 | context effect |

Dense configs run on every labelled query (1,399 across the 7 datasets).
Rerank configs run on the best dense config per dataset, top-`--rerank-depth`
candidates, for at most `--rerank-sample` labelled queries per dataset
(see the task file `task/task_long_context_tables.md`, A4.7, for why).

## Changes for the FinDER context-aware run (read this before re-running)

Rule of thumb: if it is not listed under "different", do exactly what you did
for the earlier run.

**Prerequisite (do this first):** Cell 3 does `git clone` from GitHub, so push
`worktree-long-context-colab` before you open Colab. After Cell 3, check that
`!git rev-parse HEAD` matches `git rev-parse worktree-long-context-colab` on the
Mac; otherwise Colab is still on the old code and the new flags are unknown.

**Same as the earlier run**

- Cells 1-5 and the Drive layout (`ART=/content/drive/MyDrive/findex_runs`).
- `--resume` and `--max-minutes 55`: re-run the same cell if it stops.
- Dense indexes are reused unchanged: the dense index already embeds the
  title, so the D2 `finder` index is loaded from `$ART/indexes/`, not rebuilt.
- Plain FinDER rows (`finder|D2|R0/R3/R4`, depth 30) still run in the same
  command; those already finished are skipped by `--resume` (their rerank
  scores also come from the untagged `rerank_cache/` files).
- Same `results/long_context/` output folder (rows are added, none overwritten).

**Different (specific to this run)**

1. New flag `--finder-context`. It only affects the `finder` dataset and ADDS
   rows with dense id `D2+ctx`; it never replaces the plain rows.
2. Code must be re-cloned from the branch (Cell 3), see the prerequisite above.
3. New rerank score files: `$ART/rerank_cache/*__title.jsonl` (reranker input
   is `title\ntext`, so it cannot share the plain cache).
4. New result keys: `finder|D2+ctx|R0`, `finder|D2+ctx|R3`, `finder|D2+ctx|R4`.
   Recipe: expanded query -> dense + title BM25 CombSUM (alpha 0.2), rerank
   with the raw query, beta 0.1 blend with the stage-1 score, ticker filter.
5. Reranking depth is the whole top-100 pool (not `--rerank-depth 30`): about
   3x the pairs per query of the plain rows, over all 64 labelled FinDER
   queries (`--rerank-sample` is not applied). **Run Cell 6 calibration first**
   and check the R4 projection before launching.
6. `--rerank-on D2` is required here so the `+ctx` rows and plain rows both
   hang off D2 (otherwise the parent is the best-nDCG dense config).
7. Extra cost (not measured yet): the BM25 title index build for FinDER
   (seconds), 64 query expansions, and up to ~6.4k fresh pairs per reranker
   (R3, R4) minus whatever the ticker filter removes. R4 at 2048 tokens is the
   expensive one.

**Cell 7b: the FinDER context run** (after Cells 1-6; replaces Cell 7 for this run)

```python
EMBED_BS, RERANK_BS = 16, 8      # <- replace with the Cell 6 recommendation
!uv run python -m src.run_long_context_benchmark \
    --datasets finder --dense D2 --rerank R3 R4 --rerank-on D2 --finder-context \
    --device cuda --fp16 --embed-batch-size {EMBED_BS} --rerank-batch-size {RERANK_BS} \
    --resume --max-minutes 55 --artifacts-root $ART
```

If it prints `STOPPED ... re-run with --resume` or the session dies, re-run the
same cell (redo Cells 2-5 first if the runtime was recycled). Finished rows
are skipped and cached rerank scores are reused. Defaults not shown
(`--seed 0`, `--rerank-depth 30`, `--out-dir results/long_context`) match
Cell 7, so plain rows stay comparable.

**Cell 7c: the general FinDER run** (after Cells 1-5; adds `finder|D2+gen|*`)

`+gen` is the `+ctx` recipe without hand-written lists (doc 04, section 8): cached
LLM keywords replace the dictionary, and GLiNER names plus the Wikidata alias table
replace the id filter. Passages are tagged with the company in their title, and the
search keeps only the query's company *before* the top-100 cut. If no company is found,
words that never occur in the corpus are matched to names by edit distance (`appl`). The inputs are in
`analysis/artifacts/finder_general/` and arrive with the clone. They cover the 64
labelled queries only, and the alias table was built from the tickers in the FinDER ids, so
`+gen` is still a FinDER result, not proof that the method works on any corpus. The weights are unchanged (alpha 0.2, beta 0.1).

```python
EMBED_BS, RERANK_BS = 16, 4      # T4 calibration
!uv run python -m src.run_long_context_benchmark \
    --datasets finder --dense D2 --rerank R3 R4 --rerank-on D2 --finder-general \
    --device cuda --fp16 --embed-batch-size {EMBED_BS} --rerank-batch-size {RERANK_BS} \
    --resume --max-minutes 55 --artifacts-root $ART
```

**Cell 7d: one setup for all 7 datasets** (after Cells 1-5; adds `<dataset>|D2+uni|*`)

`+uni` applies the same steps and weights everywhere: cached LLM keywords, `bge-m3` + title-aware
BM25 (0.8 / 0.2), a year filter before the top-100 cut, then `bge-reranker-v2-m3` @ 2048 on the
top 100 with the 0.1 stage-1 blend. The year filter drops a passage only if it mentions other years
and not the one asked for; passages with no year stay. There is no company filter, because only
FinDER and FinanceBench have titles that name the company.

```python
EMBED_BS, RERANK_BS = 16, 4      # T4 calibration
!uv run python -m src.run_long_context_benchmark \
    --dense D2 --rerank R4 --rerank-on D2 --unified \
    --device cuda --fp16 --embed-batch-size {EMBED_BS} --rerank-batch-size {RERANK_BS} \
    --resume --max-minutes 55 --artifacts-root $ART
```

Re-run the same cell until it no longer prints `STOPPED`. It also computes plain `multiheirtt|D2|R4`,
which the first run skipped (it reranked D1 there). Look at `D2 R0->D2+uni R4` and `D2->D2+uni R4`.
The keywords come from `src.build_query_keywords` and arrive with the clone.

**Cell 7e: the same with SPLADE** (adds `<dataset>|D2+uni_splade|*`)

Run it after 7d has finished, in the same notebook. Do not run both at once from two notebooks: they
write the same `benchmark.json` and rerank cache on Drive, so one would overwrite the other's results.
Running them in order also reuses the rerank scores of every passage both versions found.

```python
!uv run python -m src.run_long_context_benchmark \
    --dense D2 --rerank R4 --rerank-on D2 --unified --sparse splade \
    --device cuda --fp16 --embed-batch-size {EMBED_BS} --rerank-batch-size {RERANK_BS} \
    --resume --max-minutes 55 --artifacts-root $ART
```

Compare `D2+uni->D2+uni_splade R0` and `R4`. SPLADE reads only the first 512 tokens of a passage and
BM25 reads all of it, so expect SPLADE to be at a disadvantage on the long table passages.

**Cells 7f to 7h: rerank the table search** (after Cells 1-5; table datasets only)

Takes the 100 best passages of the word-based table search (`experiments/multihiertt/table_search`), scores them again with a
reranker at 2048 tokens, and measures time and resources. No embedding index is needed. The runs above are not touched: results go
to their own folder, `$ART/results/table_rerank/`.

| Dataset | Questions | Search only, nDCG@10 |
|---|---:|---:|
| ConvFinQA (development half) | 63 | 0.765 |
| MultiHiertt (development half) | 146 | 0.259 |
| FinQA | 344 | 0.697 |
| TAT-QA | 498 | 0.663 |

**7f: quick check of both models, 5 questions per dataset.** Look at `minutes for all` in the last tables to see how long 7g and 7h need.
These questions count towards the full run.

```python
!uv run python -m src.run_table_rerank --model=bge --limit=5 --device=cuda --fp16 --artifacts_root=$ART
!uv run python -m src.run_table_rerank --model=qwen --limit=5 --device=cuda --fp16 --artifacts_root=$ART
```

**7g: BGE (`BAAI/bge-reranker-v2-m3`), all questions**

```python
!uv run python -m src.run_table_rerank --model=bge --device=cuda --fp16 --artifacts_root=$ART
```

**7h: Qwen (`Qwen/Qwen3-Reranker-0.6B`), all questions**

```python
!uv run python -m src.run_table_rerank --model=qwen --device=cuda --fp16 --artifacts_root=$ART
```

Each cell stops by itself after 55 minutes and prints `STOPPED`. Run the same cell again (Cells 2-5 first if the runtime was
recycled) until it prints `DONE`. Do not run two of them at once: they write the same report. The default batch size is 4. If the GPU runs
out of memory it is halved automatically; on a larger GPU add `--batch_size=16`.

**Download** the folder `$ART/results/table_rerank/`:

| File | Contents |
|---|---|
| `report.md` | **Start here.** Scores of the search, the reranker alone and two mixes; time, memory, GPU load and energy |
| `per_query.csv` | nDCG@10 and the rank of the first correct passage for every question and mix |
| `scores/*.jsonl` | Reranker scores, seconds and tokens per question |
| `pools/*.jsonl` | The 100 passages per question from the search |
| `sessions.jsonl`, `env.jsonl` | Resources per session; GPU, versions and settings |

The mix is chosen on ConvFinQA and MultiHiertt. FinQA and TAT-QA are only read with that choice.

Report only (no GPU work), e.g. after a stop or to re-render:

```python
!uv run python -m src.run_long_context_benchmark --report-only --artifacts-root $ART
```

**Download afterwards** (from `$ART`):

- `results/long_context/`: `report.md`, `benchmark.json`, `per_query.csv`,
  `per_query/finder__D2+ctx__*.csv`, `raw_runs/finder__D2+ctx.json`,
  `cost.json`, `env.json`
- `rerank_cache/*__title.jsonl`

**Look at first in `report.md`:** the paired rows `D2->D2+ctx R0` and
`D2->D2+ctx R4` (also `R3`). They only appear if BOTH the plain and the `+ctx`
row exist for that reranker, so if the plain `finder|D2|R3/R4` rows were never
run on D2 before, this command computes them too (depth 30, extra time). Only
64 queries, so check that the CI excludes 0.

Not verified yet: this mode has only run against stub models in
`tests/test_long_context.py`; nothing has been run on a real GPU or Drive.

The query expander is a single hook (`Runner.expand_query`, currently
`DeterministicExpander`), so an automated expander can be swapped in later.

## 0. One-time prerequisites

1. **Push the code.** Colab cannot see local, uncommitted work. The runner
   lives on branch `worktree-long-context-colab` (or whatever you merge it to).
2. **Put the data on Drive.** Upload `icaif-24-finance-rag-challenge.zip`
   (20 MB, from `data/`) to `MyDrive/findex_runs/`. It already unzips to the
   `data/<name>.jsonl/corpus.jsonl` layout that `src.data_reader` expects.
3. **Private repo?** In Colab: *Secrets* (key icon) → add `GH_TOKEN`
   (fine-grained, read-only on the repo) and enable notebook access. Never paste
   the token into a cell.
4. **GPU runtime:** *Runtime → Change runtime type → T4 GPU*.

Drive layout after a run (`ART=/content/drive/MyDrive/findex_runs`):

```
findex_runs/
├── icaif-24-finance-rag-challenge.zip
├── indexes/                 # one folder per (dataset, model, window); embeddings.npy fp16
├── rerank_cache/            # pair scores, never recomputed
└── results/long_context/    # <- the files you analyse (see §3)
```

## 1. Notebook cells (in order)

Create a new Colab notebook and paste one block per cell.

**Cell 1 — runtime check (fail fast on CPU / wrong GPU)**

```python
import subprocess, torch
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
assert torch.cuda.is_available(), "No GPU: Runtime > Change runtime type > T4 GPU"
mem_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
assert mem_gb >= 15, f"Need >=15 GB GPU, got {mem_gb:.1f}"
x = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
print("fp16 matmul ok:", (x @ x).float().abs().mean().item() > 0, "| capability", torch.cuda.get_device_capability(0))
```

**Cell 2 — mount Drive, set paths** (HF model cache stays on fast local disk)

```python
from google.colab import drive
drive.mount("/content/drive")
import os
os.environ["ART"] = "/content/drive/MyDrive/findex_runs"
os.environ["EMBEDDING_CACHE_DIR"] = "/content/hf_cache"   # read by src/retrieval/indexing.py
os.environ["HF_HOME"] = "/content/hf_cache"                # used by the cross-encoder
os.makedirs(os.environ["ART"], exist_ok=True)
```

**Cell 3 — code** (set `BRANCH`; public repos need no token)

```python
from google.colab import userdata
BRANCH = "worktree-long-context-colab"
try:
    token = userdata.get("GH_TOKEN") + "@"      # private repo
except Exception:
    token = ""                                   # public repo
%cd /content
!rm -rf /content/findex
!git clone --branch {BRANCH} https://{token}github.com/Abby3017/findex.git /content/findex
%cd /content/findex
!git rev-parse HEAD
```

**Cell 4 — environment** (uv fetches the managed Python 3.14 + locked deps)

```python
!pip -q install uv
!uv sync
!uv run python -c "import torch, sentence_transformers, transformers; print(torch.__version__, torch.version.cuda, sentence_transformers.__version__, transformers.__version__)"
```

If `torch.cuda.is_available()` is `False` inside `uv run` (it printed `None` for
`torch.version.cuda`), the resolved wheel is CPU-only: run
`!uv pip install torch --index-url https://download.pytorch.org/whl/cu126` and
repeat the check.

**Cell 5 — data** (unzip from Drive, verify)

```python
!mkdir -p data && unzip -oq $ART/icaif-24-finance-rag-challenge.zip -d data
!uv run python -m src.data_reader
```

Expect the 7-row overview (corpus sizes 92 … 13,867 … 10,475). The runner also
writes a per-dataset **fingerprint** to `env.json`; compare it with the value
from your Mac (`results/long_context*/env.json`) to prove both sides see
identical data.

**Cell 6 — calibration (~3 min). Always run this first on a new GPU.**

```python
!uv run python -m src.run_long_context_benchmark --calibrate --device cuda --fp16 \
    --artifacts-root $ART
```

It embeds 256 random FinQA chunks and reranks 256 pairs at 2048 tokens for
several batch sizes, prints tokens/s, and ends with

```
Recommended: --embed-batch-size N --rerank-batch-size M
Projected (compute only, add ~50%): {'D2_index_min': ..., 'R4_26k_pairs_min': ...}
```

Use those two batch sizes below. The task file estimated ~15 min for the D2
index and ~17 min for R4 on 26k pairs; **if a projection is more than 2× that,
stop and re-plan** (lower `--rerank-depth`/`--rerank-sample`, or skip D1/R2/R3).
Results are saved to `$ART/results/long_context/calibration.json`.

**Cell 7 — the benchmark (all 7 datasets)**

```python
EMBED_BS, RERANK_BS = 16, 8      # <- replace with the Cell 6 recommendation
!uv run python -m src.run_long_context_benchmark \
    --datasets finqabench financebench tatqa convfinqa finqa finder multiheirtt \
    --dense D0 D1 D2 --rerank R0 R1 R2 R3 R4 \
    --device cuda --fp16 --embed-batch-size {EMBED_BS} --rerank-batch-size {RERANK_BS} \
    --rerank-depth 30 --rerank-sample 200 --seed 0 \
    --artifacts-root $ART --resume --max-minutes 55
```

`--max-minutes 55` makes the run stop cleanly at a safe point (it prints
`STOPPED ... re-run with --resume`). **If it stopped, or the session died, just
re-run this same cell** (re-doing Cells 2–5 first if the runtime was recycled):
finished (dataset, config) pairs are skipped, indexes are reloaded from Drive,
and rerank scores come from `rerank_cache/`.

Expected on a T4 (estimates from the task file; replace with your calibration):
indexes ≈ 25 min total, first-stage retrieval ≈ 10 min, reranking ≈ 40 min,
i.e. ≈ 1.5 h → usually two `--max-minutes 55` passes.

**Cell 8 — report + quick look**

```python
!uv run python -m src.run_long_context_benchmark --report-only --artifacts-root $ART
print(open(f"{os.environ['ART']}/results/long_context/report.md").read()[:6000])
```

## 2. Running a subset (cheaper / debugging)

```bash
# smoke test: smallest dataset, only the headline comparison
uv run python -m src.run_long_context_benchmark --datasets finqabench \
    --dense D0 D2 --rerank R0 R4 --rerank-sample 20 \
    --device cuda --fp16 --artifacts-root $ART --out-dir results/long_context_smoke

# only the table-heavy datasets, no reranking yet (fast)
... --datasets tatqa convfinqa finqa multiheirtt --dense D0 D2 --rerank R0
```

Use a different `--out-dir` for experiments you don't want mixed into the main
`benchmark.json`. Indexes and the rerank cache are shared across out-dirs
(they are keyed by model/window/cleaner), so nothing is re-embedded.

## 3. What lands on Drive (`results/long_context/`) and how to read it

| File | Contents |
|---|---|
| `report.md` | **Start here.** Aggregate table (with the paired `R0@sample` baseline), length-bucket nDCG, failure budget, pool-recall depth curve, paired-bootstrap CIs, cost table |
| `benchmark.json` | aggregate metrics per `dataset\|dense\|rerank` + the run's arguments |
| `per_query.csv` | one row per (dataset, dense, rerank, query): nDCG@10, MRR@10, Recall@10, hits, first relevant rank, pool rank, pool recall @10/20/30/50/100, longest relevant chunk (M3 tokens) and its length bucket, top-10 ids |
| `per_query/*.csv` | the same, one shard per config (the resume unit) |
| `raw_runs/*.json` | first-stage top-100 `[corpus_id, score]` per labelled query |
| `cost.json` | index build time, docs/s, query latency p50/p95, rerank pairs/s, peak GPU GB, index size |
| `env.json` | GPU, CUDA/torch/transformers versions, git SHA, batch sizes, **dataset fingerprints** |
| `calibration.json` | measured throughput + batch-size recommendation from Cell 6 |

Analyse in Colab/Drive directly, or download `findex_runs/results/long_context/`
(and optionally `indexes/`, ~70 MB total) and run locally:

```bash
uv run python -m src.run_long_context_benchmark --report-only \
    --artifacts-root ~/Downloads/findex_runs      # rebuilds report.md from per_query/*.csv
```

```python
import pandas as pd
pq = pd.read_csv("results/long_context/per_query.csv")
pq[pq.rerank == "R0"].groupby(["dataset", "dense"])["ndcg@10"].mean().unstack()
```

### Browse the results in your local Phoenix (Arize)

Colab can't reach the Phoenix on your Mac, so the run stays Phoenix-free and
you replay the downloaded artifacts into Phoenix afterwards:

```bash
# 1) download Drive's findex_runs/ (at least results/long_context/ and rerank_cache/) to ~/Downloads/findex_runs
# 2) start Phoenix (or skip: the importer starts one on :6006 if none is running)
PHOENIX_WORKING_DIR=phoenix_data uv run phoenix serve
# 3) import (needs the local data/ for query text; --with-text adds document text to spans)
uv run python -m src.phoenix_import --artifacts-root ~/Downloads/findex_runs \
    --data-dir data --with-text
```

- **Traces** — project `lc_<dataset>`, one span per (config, query). Filter on
  `attributes.config == "D2"` / `"D2+R4"` or `attributes.length_bucket`; sort by
  the `ndcg@10`, `hit@10`, `pool_recall@100` annotations to find the worst
  queries; open a span to see the query, top-10 documents + scores and the
  relevant ids. `pool_rank = -1` means the first stage never found the relevant
  chunk (reranking can't fix those).
- **Experiments** — datasets `lc_<dataset>` (D0/D1/D2, all labelled queries) and
  `lc_<dataset>__sample` (R0@sample and R1..R4 on the sampled queries). Open the
  dataset → *Experiments* → select two or more → *Compare* for a per-query
  side-by-side of every metric.
- **Diff CSV** — `results/long_context/phoenix_diffs.csv` lists per query the
  rescues (miss → hit) and regressions (hit → miss) for D0→D2, D1→D2, D0→D1,
  R1→R4, R3→R4, R0→R4. `--mode diffs` writes only this file, with no server needed.
- Re-running skips configs already imported (state in `phoenix_data/`);
  `--force` re-imports them (duplicates in the UI; delete the project there first).
- Use `--base-url http://host:6006` (or `PHOENIX_BASE_URL`) for a Phoenix
  that is not on localhost:6006.

How to interpret (see the task file, A4.3–A4.5):

- **D1 vs D2** isolates *context length*; **D0 vs D1** isolates *the model*.
  Gains concentrated in the `513-1024` / `1025-2048` buckets ⇒ context effect;
  flat gains across buckets ⇒ model effect only.
- A comparison counts only if the paired-bootstrap 95 % CI excludes 0
  (`significant` column). Small datasets (finqabench n=30, financebench n=45)
  rarely will.
- Rerank rows are on a sample: compare against `R0@sample`, never the
  full-set `R0`.
- Local nDCG covers ~30 % of the labels — a proxy, not the leaderboard.

## 4. Cross-check against the Mac (acceptance test)

Run the same config locally on `finqabench` and compare nDCG@10 with Drive's:

```bash
uv run python -m src.run_long_context_benchmark --datasets finqabench \
    --dense D2 --rerank R0 --device mps --embed-batch-size 4 \
    --out-dir results/long_context_mac
```

fp16 (Colab) vs fp32 (Mac) should agree to within ~0.002 nDCG@10.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `CUDA out of memory` | lower `--embed-batch-size` / `--rerank-batch-size` (4 / 2 are safe); long chunks are embedded first, so OOM shows up in the first minute |
| Very slow, GPU idle | missing `--fp16` (≈ 4× slower on T4) or `--device` left on `auto` with a CPU runtime |
| `ValueError: Index at ... does not match this indexer` | an index folder was built with a different model/window/cleaner. Folders are model-aware, so this means someone changed `--cleaner` or hand-copied a folder: delete that folder to rebuild |
| `ValueError: ... not in the supplied corpus` | the data on Colab differs from what the index was built on: compare `dataset_fingerprints` in `env.json` |
| Session recycled | redo Cells 2–5, then re-run Cell 7 (`--resume`); `indexes/` and `rerank_cache/` on Drive persist |
| Drive writes feel slow | expected for many small files; the runner writes few large ones (npy, jsonl, csv) |
| No T4 available | try later, or run the same cells on Kaggle Notebooks (free P100 / T4 ×2; attach the competition data and skip Cell 5's unzip, pointing `--data-dir` at the attached dataset) |
