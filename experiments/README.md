# Reproducing the paper experiments

These are executable evaluations, not scripts that copy published scores. They
load the released model or fit the named baselines, save predictions, rescore
them, and compute uncertainty using the benchmark's sampling unit. No import
from the development `tabular` repository is needed.

```text
experiments/
  empirical/
    tabular/          MissBench and UCI; shared masks and nine baselines
    recsys/           MovieLens 100K and Netflix small, including SVD++
    causal/           CPS, Kansas and California-smoking placebo panels
    llm/              MTEB, MMLU, Merged and BenchPress score completion
  synthetic/
    latent_factors/   Layerwise held-out ridge readout of CLS representations
    group_structure/  Single-matrix row-group clustering and embedding plots
  prepare.py          Export/verify result-free portable input bundles
  download.py         Acquire public RecSys and LLM inputs
  report.py           Independent rescoring, coverage and confidence intervals
  plot.py             Bar plots from newly computed empirical summaries
```

MRI, training, specialist/ensemble evaluations, and MovieLens 1M/10M are outside
this collection. Baseline training on each benchmark matrix is part of its
evaluation; MatrixFormer's pretrained network weights are never updated.

## 1. Install

Run commands from the **repository root**, using Python 3.10 on Linux. The
`experiments` modules live in this checkout, not the installed inference wheel.
Use a separate environment so optional baseline dependencies do not affect an
existing inference or training installation.

```bash
python3 -m venv .venv-experiments
source .venv-experiments/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e '.[experiments]' -c experiments/constraints.txt
python -m pip install -r experiments/requirements-baselines.txt -c experiments/constraints.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Install the appropriate PyTorch build for the machine before these commands if
needed; see the root README. Baseline builds may require a C/C++ compiler. The
constraints pin the numerical libraries and baseline versions used in the
archived runs. PyTorch 2.11.0 was used for the validation recorded in
[VALIDATION.md](VALIDATION.md). Hardware, BLAS and CUDA differences can change
floating-point reductions; CPU/float32 is useful for smoke checks, not a promise
of bitwise equality with CUDA/BF16 results.

Only the causal estimator baselines need these additional dependencies:

```bash
python -m pip install -r experiments/requirements-causal.txt -c experiments/constraints.txt
python -m pip install --no-deps synthdid==0.10.1
```

The separate `--no-deps` install is intentional: SynthDiD's published metadata
pins an incompatible, older NumPy/Pandas stack. Its runtime dependencies are
installed explicitly in `requirements-causal.txt`. CausalPFN downloads its own
pretrained weights. Neither package is needed for MatrixFormer panel completion.

## 2. Prepare inputs

Follow [DATA.md](DATA.md) before launching a full run. Set:

```bash
export DATA="$PWD/experiments/data"
export OUT="$PWD/experiments/outputs"
mkdir -p "$OUT"
```

`DATA` must contain `tabular/`, `recsys/`, `causal/`, and `llm/`, each with a
`manifest.json`. Public download commands are available for RecSys and LLM.
Exact tabular and causal reproduction needs the separately distributed frozen
input bundle. **This checkout does not contain that bundle or a public download
URL for it.** Export instructions and checksums are provided; do not replace the
registered data with similarly named datasets and call it the same experiment.

```bash
for suite in tabular recsys causal llm; do
  python -m experiments.prepare verify --data "$DATA/$suite"
done
```

## 3. Run empirical evaluations

Default weights are the pinned single-model release `Tabimpute/MatrixFormer`,
revision `c087f334e9edaff2e29de9e86f01131d0fccd63e`. The model loader checks its
SHA-256. `--checkpoint weights/checkpoint.pth --config weights/config.json`
selects explicit local weights; their hashes are recorded and changing them
requires a new output directory. All empirical runs use the standard matrix
orientation, distributional-mean predictions and no ensemble.

Start with a cheap CPU smoke run. `--limit` marks an output as partial; a smoke
run must not be used as a full-suite score.

```bash
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/smoke-knn" --methods knn --device cpu --limit 1
```

### Tabular: MissBench and UCI

```bash
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/tabular-model" --methods matrixformer --device cuda
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/tabular-cpu" --device cpu \
  --methods missforest knn hyperimpute mice ice softimpute --timeout-seconds 86400
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/tabular-neural" --device cuda \
  --methods miwae gain notmiwae --timeout-seconds 86400
python -m experiments.report --data "$DATA/tabular" \
  --runs "$OUT/tabular-model" "$OUT/tabular-cpu" "$OUT/tabular-neural" \
  --output "$OUT/tabular-report"
python -m experiments.plot --summary "$OUT/tabular-report/summary.csv" \
  --output "$OUT/tabular-plots" --panel Overall
```

Both suites use all eleven registered mechanisms and rates 0.1 through 0.5.
Use `--suite missbench` or `--suite uci` to run one suite, and `--rates 0.4` to
reproduce a single-rate analysis. Apply the same `--rates` filter to `report`.
There is no train/test split of rows. MissBench has 41 unique matrices after
deduplication, despite the original collection having 42 names; UCI has twelve.
See [PROTOCOLS.md](PROTOCOLS.md) for dataset identities, masks and the exact
scoring definition. A single 0.4-rate analysis is not the all-rate paper result.

### Recommendation

```bash
python -m experiments.empirical.recsys.run --data "$DATA/recsys" \
  --output "$OUT/recsys-model" --methods matrixformer --device cuda
python -m experiments.empirical.recsys.run --data "$DATA/recsys" \
  --output "$OUT/recsys-baselines" --device cpu \
  --methods MF SVD PMF UserKNN ItemKNN SVDpp --timeout-seconds 86400
python -m experiments.report --data "$DATA/recsys" \
  --runs "$OUT/recsys-model" "$OUT/recsys-baselines" --output "$OUT/recsys-report"
```

`SVD` is Cornac's **Biased MF**, not generic truncated SVD. `SVDpp` is Surprise's
SVD++ through a Cornac adapter. Frozen splits, rating-specific bias/user-scale
normalization, 2000-by-1000 overlapping contexts, train-range clipping and
equal-user scoring are retained. Calling the generic `model.impute()` directly
on ratings is **not** the paper's recommendation recipe.

### Causal panel completion

```bash
python -m experiments.empirical.causal.run --data "$DATA/causal" \
  --output "$OUT/causal-model" --methods matrixformer --device cuda
python -m experiments.empirical.causal.run --data "$DATA/causal" \
  --output "$OUT/causal-cpu" --device cpu \
  --methods sdid sc did knn softimpute hyperimpute T-learner
python -m experiments.empirical.causal.run --data "$DATA/causal" \
  --output "$OUT/causal-pfn" --device cuda --methods CausalPFN
python -m experiments.report --data "$DATA/causal" \
  --runs "$OUT/causal-model" "$OUT/causal-cpu" "$OUT/causal-pfn" \
  --output "$OUT/causal-report"
```

The bundle contains 3,000 placebo draws. Reconstruction error and treatment
effect error are separate metrics. The panel adaptation for T-learner/CausalPFN
uses control-outcome prediction for reconstruction and fitted treatment effects
for the effect metric; both prediction arrays are retained. This is not a
generic supervised CATE benchmark. Reports include raw-unit errors and the
paper's fixed-reference normalized scores; their scoring endpoints are included
without requiring any old ensemble model. Details are in [PROTOCOLS.md](PROTOCOLS.md).

### LLM benchmark-score completion

```bash
python -m experiments.empirical.llm.run --data "$DATA/llm" \
  --output "$OUT/llm-model" --methods matrixformer --device cuda
python -m experiments.empirical.llm.run --data "$DATA/llm" \
  --output "$OUT/llm-ridge" --methods kernel_ridge --device cpu
python -m experiments.report --data "$DATA/llm" \
  --runs "$OUT/llm-model" "$OUT/llm-ridge" --output "$OUT/llm-report"
```

This evaluates four score matrices, ten folds, three task-selection rules and
budgets 1–15: 1,800 settings per method. It predicts missing benchmark scores,
not token sequences. Fold statistics and task selections are fitted on context
rows only. The logit-ridge comparison in the paper covers the smaller MI subset:

```bash
python -m experiments.empirical.llm.run --data "$DATA/llm" \
  --output "$OUT/llm-logit" --methods logit_ridge --device cpu \
  --datasets merged benchpress --selections mi --budgets 5 10 15
python -m experiments.report --data "$DATA/llm" \
  --runs "$OUT/llm-model" "$OUT/llm-ridge" "$OUT/llm-logit" \
  --datasets merged benchpress --selections mi --budgets 5 10 15 \
  --output "$OUT/llm-mi-report"
```

## 4. Run synthetic representation probes

No external data is needed; matrices and masks are regenerated from fixed seeds.

```bash
python -m experiments.synthetic.group_structure.run \
  --output "$OUT/groups" --device cuda
python -m experiments.synthetic.latent_factors.run \
  --output "$OUT/factors" --device cuda --checkpoint-release paper
```

The group probe uses **one** 64-by-64 matrix with four row groups, noise SD 0.25,
40% observed entries and seed zero. It saves pooled embeddings, K-means
assignments, ARI at every block, and a construction/ARI/scatter figure. There is
no averaging over matrices or column-group experiment in this figure.

The factor probe uses 90 matrices, three rank/size ratios, layers 0–8 and
eight-fold ridge readouts. It saves layer scores and out-of-fold example
predictions, plus separate row/column curves and filmstrips at layers 0/2/4/6/8.
These are linear probes, not fine-tuning of MatrixFormer.

**Checkpoint exception:** the published latent-factor figure was generated with
an earlier checkpoint, available at `Tabimpute/TabImpute`, revision
`9c24f63ce5973b1a7fd694485b20ab4d6973be17`, under `matrixformer/`. The default
`--checkpoint-release paper` pins and verifies those weights. Use
`--checkpoint-release current` to run the same probe with the current model;
that is a new experiment, not an exact reproduction of the published figure.
The group figure and empirical evaluations use the current checkpoint.

Synthetic probes retain dense intermediate representations and can use more
memory than streamed imputation, particularly at 512-by-512. They emit one layer
at a time. Start with `--limit 1` for the factor probe if checking a new machine.

## 5. Parallelism, resumption and output audit

Every empirical runner and the factor runner accept `--shards N --shard-index I`.
Shards select disjoint case indices; use the **same filters, versions and recipe**
on each machine, with a separate output directory per shard. For example, run
these on two workers, not in the same directory:

```bash
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/knn-0" --methods knn --shards 2 --shard-index 0
python -m experiments.empirical.tabular.run --data "$DATA/tabular" \
  --output "$OUT/knn-1" --methods knn --shards 2 --shard-index 1
python -m experiments.report --data "$DATA/tabular" \
  --runs "$OUT/knn-0" "$OUT/knn-1" --output "$OUT/knn-report"
```

Reissuing the identical command resumes and skips checksum-verified successes.
Add `--retry-failed` to retry failed cases. Changes to model/config, source code,
environment or run options require a fresh output directory: old predictions
must not be silently mixed into a new recipe. A filesystem lock prevents two
writers from using one output directory. Duplicate cases across shards are
rejected, even if the scores agree.

Run different methods in separate processes/output directories when appropriate.
`--threads` bounds PyTorch and BLAS pools; some reference methods deliberately
retain their own single-thread settings. CPU runs hide CUDA. MIWAE/GAIN depend
on HyperImpute's backend; not-MIWAE accepts the requested device explicitly.
Do not assume a CPU-only baseline gets faster merely by using `--device cuda`.
Wall-time alarms record failures, not scores; some native kernels can defer
Python signal handling, so use a scheduler's process timeout for hard limits.

Each run writes `run.json` (recipe, hashes, versions), `records/**/*.json`
(scores/status/timing), matching `.npz` predictions, and `status.json`.
Reporting reopens predictions and independently recomputes every score. It
writes `coverage.csv`, `per_case.csv`, applicable per-dataset/per-user tables,
`summary.csv`, and `audit.json`. Failed or pending cases remain visible; a
method with incomplete coverage does **not** receive a full-suite summary.
Plot files are PDF/PNG and are derived from these summaries only. They are
reproducible scientific plots, not byte-for-byte copies of manuscript layout.

See [PROTOCOLS.md](PROTOCOLS.md), [DATA.md](DATA.md), [VALIDATION.md](VALIDATION.md)
and [provenance.json](provenance.json) for definitions, input requirements,
checked parity and the original implementation sources.
