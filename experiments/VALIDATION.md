# Packaging validation

Checked on 2026-12-07, on CPU with one computational thread. This is a
portability/parity audit, **not a new full benchmark campaign**. No GPU training
or MRI evaluation was interrupted, and no paper figures/results were replaced.

## Archived-result parity

These are individual smoke cases, not suite averages:

| Evaluation | Case | Result from packaged runner | Comparison |
| --- | --- | --- | --- |
| Tabular K-NN | EgyptianSkulls, MCAR, rate 0.4, seed 0 | NRMSE 1.0310361545288633 | Exact archived score |
| LLM kernel ridge | MTEB, fold 0, entropy, budget 1 | RMSE 0.637875350012806; R² 0.7285299324626112 | Exact archived scores |
| LLM logit ridge | Merged, fold 0, MI, budget 5 | RMSE 1.061377100168912 | Agrees to all ten stored CSV decimal places |
| Causal K-NN | CPS hours/abort-ban, draw 1 | RMSE 0.8501288890838623; absolute ATT error 0.21121367812156677 | Exact archived scores |
| Cornac Biased MF | MovieLens 100K frozen split | User-mean RMSE 0.899831175719489; MAE 0.7430130014630236 | Exact archived scores and 1,000-replicate bootstrap bounds |

Float64 conversion **before** tabular preprocessing is required for parity;
float32 changes K-NN tie resolution on the first tabular case.

## Input and synthetic checks

- Regenerated an example from **each of the eleven** registered missingness
  mechanisms and matched its saved mask exactly.
- Recreated the row-group example; all seven stored arrays (including truth,
  mask, labels and context) match the original figure's inputs exactly.
- Public Cornac acquisition recreates every frozen rating array exactly for
  **both** MovieLens 100K and Netflix small.
- Public LLM acquisition verifies four matrix checksums and rebuilds all 40
  folds. With the pinned task-order metadata, all 2,040 discrete arrays match;
  the largest floating covariance/statistic difference is below 9.4e-13.
  Recomputing greedy entropy orders without pinning changes tied selections
  under those tiny differences, so reselection is explicitly opt-in.
- A tiny two-block architecture loaded with the same state dict as the original
  implementation gives exactly equal layerwise embeddings in float32.
- The released full model completes an 8-by-6 CPU input with finite predictions
  and exactly preserved observed entries. All nine representation layers are
  finite with the expected CLS borders.
- The complete one-matrix group probe runs and renders its PDF/PNG. CPU/float32
  ARI is -0.016149596260093498 before attention and 1.0 after block eight.
- The factor probe downloads/verifies the pinned paper checkpoint and runs one
  128-by-128, rank-two, seed-zero matrix. Its layerwise row/column R² values
  differ from the archived figure data by at most 1.03e-6. Final row/column R²
  are 0.995404994596137 / 0.9986633370840886. Both curves and filmstrips render.

## Execution and reporting checks

- A 16-case tabular fixture verifies equal weighting in the order
  seed → rate → pattern → dataset and reports two independent dataset units.
- Identical commands resume without rewriting successful predictions. Changed
  run options, duplicate merged cases and corrupted prediction files fail.
- A one-case partial run produces coverage information and **no** full-suite
  summary. Complete fixture results render a bar plot with confidence intervals.
- A declared method with no attempted cases appears as fully pending in the
  coverage report and receives no summary; completed methods remain reportable.
- The fixed causal normalization covers all 3,000 registered draw IDs. Two
  actual SDiD reruns verify the per-draw transform and propagated confidence
  interval to floating CSV precision. Raw-unit metrics remain available.
- SDiD, SC, DiD and T-learner run on a real CPS draw. The pinned CausalPFN weights
  load on CPU and produce finite control-only outcome and CATE predictions on
  a small input. These are smoke checks, not a full rerun of those baselines.
- Python compilation, CLI `--help` checks and undefined-name checks pass.
  The optional baseline install command resolves in pip's dry-run against the
  validation environment. Installed HyperImpute sources match the official
  0.1.17 wheel; there is no dependency on an unrecorded local package patch.
- Input-bundle files verify against their manifests. The portable archive's
  byte count and SHA-256 are recorded in `data_catalog.json`.

## Limits

The entire neural-baseline suite, all 90 factor matrices, and full GPU benchmark
runs were not repeated during packaging. A completely fresh environment install
was not performed; the documented dependency constraints and optional baseline
environments were checked using the available installations. Tiny CPU/GPU or
BLAS differences remain possible. Public distribution of the tabular/causal
input archive is still required for an external reader to run those exact
experiments; see [DATA.md](DATA.md).
