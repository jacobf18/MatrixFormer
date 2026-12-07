# Evaluation protocols

These definitions preserve the registered computations. They are not inferred
from rounded paper tables. Inference preprocessing, evaluation normalization and
the independent unit for confidence intervals are different concepts.

## Tabular imputation

- Complete numerical matrices are frozen before masking, with no row train/test
  split. MissBench has **41 unique matrices**: the original 42-name inventory
  contains duplicate `appendicitis_test` / `appendicitis_test_edsa` data.
- The twelve-matrix UCI inventory includes `statlog_landsat_satellite` (UCI
  ID 146, 6,435 by 36). An old archive called this `blood_transfusion`; the
  dataset identity, not that erroneous label, determines this reproduction.
  All numerical shapes/hashes are in `data_catalog.json`.
- Rates are 0.1, 0.2, 0.3, 0.4 and 0.5, with five seeds per stochastic
  dataset/mechanism/rate. Deterministic polarization is evaluated once, not
  counted as five independent repetitions. Frozen eligibility exclusions are
  preserved. Rate control may yield no queried cells in small discrete cases;
  those cases cannot contribute a score.
- MCAR family: MCAR, latent, cluster. MAR family: column MAR, two-phase.
  MNAR family: self, neural, block-neural, polarization, soft polarization,
  censoring. Some internal keys still contain historical `MAR`/`MNAR` words;
  use the manifest's `family` and `pattern_label`, not a substring rule.
- Input centering/scaling uses **observed-only** per-column mean and population
  SD. Original arrays are converted to float64 before masking and baseline
  fitting, which matters for nearest-neighbor ties. MatrixFormer uses at most
  2,000 rows and 1,000 columns per context window.
- The primary error is the mean over scored columns of masked-entry RMSE
  divided by the **masked-ground-truth column population SD**. This is the
  historical saved `nrmse_original`, not RMSE divided by observed SD, nor a
  pooled-cell RMSE. Ground truth enters scoring only, never model normalization.
  Thresholds are 1e-3 for MissBench and 1e-4 for UCI. A near-constant queried
  column contributes zero only if its RMSE is also below threshold; otherwise
  it is omitted. A case with no scored columns fails, rather than reporting zero.
- Average seeds within rate, rates within pattern, and patterns within dataset;
  then average datasets equally. Family summaries average only that family's
  patterns. The 95% percentile CI uses 1,000 seed-zero bootstrap resamples of
  **datasets**, not cells, masks or dataset-pattern pairs.
- `mice` is the registered **miceforest** adapter: five completed datasets,
  five iterations, no predictive mean matching, averaged predictions. `ice`
  is HyperImpute's ICE plugin. `missforest`, `hyperimpute`, `softimpute`, `miwae`
  and `gain` use the pinned HyperImpute implementations. MIWAE has bounded
  inference chunks; not-MIWAE uses the self-masking adapter. No silently
  substituted estimator or test-set hyperparameter search is performed.

## Recommendation

- Cornac seed-123 80/20 split; test ratings for unknown training users/items are
  excluded by the original split implementation. MovieLens 100K: 943 by 1,656,
  80,000 training / 19,971 test ratings. Netflix small: 9,976 by 4,895,
  486,242 training / 121,470 test ratings.
- MatrixFormer first fits observed-rating global/row/item biases, using ridge
  penalty 3 and 30 alternating updates. Residuals use one global scale and
  user-specific variance shrinkage 20, with user scales clipped to [0.5, 2].
  It predicts overlapping-tail 2,000-by-1,000 windows, reverses normalization,
  averages overlapping predictions, and clips to the training rating range.
- RMSE and MAE are computed **per test user**, then averaged equally over users.
  This differs from pooled-rating RMSE. The 95% percentile intervals use 1,000
  seed-zero bootstrap resamples of test users. Both methods use identical users.
- Cornac model settings are explicit in `empirical/recsys/run.py`. SVD++ fixes
  the previously selected training-validation configuration: rank 20,
  20 epochs, learning rate 0.007, regularization 0.02, seed 123, cached ratings.
  This runner reproduces that selected model, not its original tuning grid.

## Causal placebo panels

- CPS: nine outcome/intervention designs, 200 draws each. Kansas: one rank-three
  semi-synthetic design, 200 draws. California smoking: simultaneous/staggered
  designs with 500 draws each. Frozen masks identify treated post-period cells.
- MatrixFormer uses observed-column scaling, the full panel context and standard
  orientation only. Predictions return to original outcome units before scoring.
- Completion error is RMSE over the hidden treated block. Effect error is
  absolute estimated ATT because placebo ATT is zero. Designs are weighted
  equally within each benchmark family. CI half-width is
  `1.96 * sqrt(sum(design_SEM**2)) / number_of_designs`; draws, not cells, are
  the replication units. Neither field is an R-squared score.
- The manuscript plots also rescale each draw's errors using the fixed minimum
  and maximum over its original seven reference methods. Those endpoints are
  retained as scoring constants in `empirical/causal/reference_scale.json`;
  one reference was the earlier ensemble, which does **not** need to be run.
  Reporting produces both raw-unit metrics and `normalized_...` metrics, with
  the same design-level aggregation and intervals. The scaling is applied
  only to evaluation errors, never inference inputs. Values outside [0, 1]
  are retained, and endpoints are not refit to the currently displayed methods.
- SDiD/SC/DiD preserve the archived reconstruction code, including its use of
  the first treated period and one set of weights for staggered panels. It is
  **not** a newly implemented cohort-specific staggered SDiD estimator.
- T-learner/CausalPFN use observed pre-period outcomes as features and fit each
  post period separately. The outcome-completion metric uses the control-only
  `mu0` prediction. The ATT metric uses fitted CATE and the factual post-period
  outcome. Placebo truth is supplied to these supervised effect estimators as
  factual data; it is not supplied to MatrixFormer's completion input. The two
  prediction arrays are stored/rescored separately. Default T-learner fitting
  is used without hyperparameter search.
  CausalPFN weights are pinned to `vdblm/causalpfn` revision
  `83aad07da1cb077cfda4236878a1b07dc9f72a54`, with a checked SHA-256.

## LLM benchmark completion

- Four released score matrices, ten row folds, three selection rules (entropy,
  mutual information, random), 15 revealed-task budgets. Context selection is
  fixed with seed 42 and capped at 3,800 rows; queries are batched in 200 rows.
  MatrixFormer uses the full context-plus-query matrix, not a 2,000-row cutoff.
- All methods share the observed selected test entries, originally observed
  unselected query entries and frozen context-only covariance/statistics.
  Originally absent benchmark scores are never used as targets.
- Targets and predictions are standardized by frozen context column statistics
  and clipped to [-10, 10]. The score called R² is
  `1 - sum((z_true - z_pred)**2) / sum(z_true**2)`, **not** the conventional
  test-sample-centered R². RMSE is in those same standardized units.
- Kernel ridge is the released Gaussian conditional mean, with ridge 0.01 and
  clipped revealed standardized inputs. Rows with no revealed observations get
  standardized prediction zero. Logit kernel ridge fits a logit-space
  covariance on context data only, dividing scores by context column maxima
  and clipping proportions to [0.001, 0.999]. It keeps the **same raw-space**
  task order, inverts the sigmoid and uses the common scoring statistics.
- Mean fold scores and 95% percentile intervals use 10,000 seed-zero resamples
  of the ten folds. The logit comparison is restricted to Merged/BenchPress,
  greedy MI and budgets 5, 10, 15 in the paper.

## Synthetic probes

Group structure uses one seeded row-only grouped matrix and the current public
checkpoint. Four independent Gaussian row profiles form 64 shuffled balanced
rows; columns have no independent groups. Add independent Gaussian noise of
SD 0.25 and reveal exactly 40% of cells. Mean-pool cell embeddings across columns,
excluding special tokens. K-means uses four clusters, 20 starts and seed
20261104; ARI uses the true row labels in the full embedding space. PCA is for
display only. Layers 0/2/4/6/8 refer to before any attention / after that block.
There are no confidence intervals over multiple matrices in this example.

Latent-factor probes generate `X = U @ V.T` from independent Gaussian factors,
divide X by its global SD and reveal Bernoulli-40% entries. Ratio 1/64 uses
sizes 128/256/512; ratios 1/32 and 1/16 use sizes 64/128/256, with ten seeds for
each size. Concatenate the twelve CLS embeddings per row/column. Targets are
U for rows and V divided by observed column SD for columns. Eight-fold shuffled
KFold (seed 0) and RidgeCV with 17 log-spaced penalties from 1e-3 to 1e5 produce
held-out predictions. Feature standardization is transductive over all rows,
as in the original probe; target fitting is restricted to training folds.
R² is averaged over factors then matrices; Student-t 95% intervals use 30
matrices per ratio. Identical pre-attention CLS features are displayed as zero
R², with undefined minimum R² recorded as null. Filmstrip examples are the
first factor of seed-zero ratio-1/64 matrices at all three sizes. The earlier
probe checkpoint is deliberately distinguished from the current checkpoint;
see the README before interpreting a new-model rerun as the published figure.
