# Frozen inputs and acquisition

The model, experimental code and data are separate artifacts. The runners need
numerical matrices, fixed masks/splits and metadata, **not previous predictions
or result tables**. Data and outputs are gitignored. Do not commit private data
or large weight files to the code repository.

`data_catalog.json` records dataset shapes and SHA-256 identities. Every portable
bundle has a relative-path `manifest.json` listing its cases and file hashes.
Runners validate the hashes before computing. Copying a bundle to another
machine does not require editing any paths in the manifest.
Small derived protocol metadata (frozen LLM task orders and fixed causal
score-normalization endpoints) are included with the code. The causal
endpoints are not current-model predictions and cannot replace an evaluation.

## Public downloads

From the repository root, after installing the experiment dependencies:

```bash
python -m experiments.download recsys --output experiments/data/recsys
python -m experiments.download llm --output experiments/data/llm
```

RecSys uses [Cornac's datasets](https://github.com/PreferredAI/cornac), creates
the seed-123 80/20 split, and verifies the user/item IDs, order and rating arrays
against the paper identities. Upstream reordering or different data causes a
failure rather than a silently changed experiment. MovieLens 100K comes from
[GroupLens](https://grouplens.org/datasets/movielens/100k/); Netflix small is
Cornac's subset, not the full Netflix Prize data.

LLM completion uses the four numerical score matrices from
[Submodular Benchmark Selection](https://github.com/smolix/benchmark-selection),
commit `f339e73fead83337dba21ab78518df3e1fd40a05`. Matrix checksums are checked
before rebuilding folds and covariance estimates. Context-only task orders are
stored in `empirical/llm/task_orders.json`, with hashes of the corresponding
row splits. This prevents tiny covariance roundoff from breaking the many tied
entropy-selection scores differently from the paper.
The sparse-covariance EM step can take several minutes. Use the frozen bundle
to retain the exact archived covariance arrays as well; recomputation may
introduce floating-point differences even with the same task selections.
`prepare_folds --reselect` runs the original selection algorithms again, but is
explicitly a new experiment rather than the default reproduction protocol.
This downloads benchmark-score matrices, not the underlying language models.

## Frozen tabular and causal bundles

**Release requirement:** the frozen tabular matrices/masks and causal placebo
draws need a separately accessible data archive. No public archive URL is
configured in this checkout. Repository code alone cannot reconstruct the exact
cohort from dataset names. Until the archive is published, obtain it from the
authors; its provenance and redistribution permissions must be retained.

The portable input export has:

| Suite | Registered cases | Contents |
| --- | ---: | --- |
| Tabular | 13,512 | 10,454 MissBench and 3,058 UCI eligible masks; complete truth matrices |
| RecSys | 2 | Frozen MovieLens 100K / Netflix-small train and test arrays |
| Causal | 3,000 | Truth, observed panels and treatment masks for each draw |
| LLM | 1,800 | Four score matrices and 40 frozen fold/context/selection files |

The tabular bundle includes one further empty-query exclusion as metadata, not
as a scored case. Case counts are not numbers of independent datasets. The
tabular/causal bundles occupy approximately 99/93 MB before archive compression;
prediction outputs, especially across all methods, can be much larger.
The combined `matrixformer-paper-inputs.tar.gz` export is about 61 MB compressed;
its exact byte count and SHA-256 are in `data_catalog.json`. It has been prepared
locally for distribution, but has not been uploaded to a public host.

After extracting a bundle with these four suite directories:

```bash
python -m experiments.prepare verify --data experiments/data/tabular
python -m experiments.prepare verify --data experiments/data/causal
```

## Export from the original research archives

For maintainers with those archives, these commands create new portable bundles.
Replace the example input paths with the locations of the actual saved inputs.
These paths are **export-time arguments**, never runtime dependencies of the
published runners. Export refuses to overwrite an existing bundle.

```bash
python -m experiments.prepare tabular \
  --campaigns /path/to/repeated_campaign /path/to/missbench_rate_expansion \
  --output experiments/data/tabular
python -m experiments.prepare recsys \
  --movielens /path/to/movielens_100k/split.npz \
  --netflix /path/to/netflix_small/split.npz --output experiments/data/recsys
python -m experiments.prepare causal \
  --benchmark /path/to/benchmark --output experiments/data/causal
python -m experiments.prepare llm \
  --matrices /path/to/benchmark-selection/data --frozen /path/to/matched_llm/frozen \
  --output experiments/data/llm
```

The tabular exporter reads the campaigns' registered complete matrices and
packed masks, validates their original hashes, deduplicates identical case IDs
and rejects conflicting inputs. It neither downloads replacement OpenML/UCI
versions nor regenerates outcomes. The causal exporter expects the `CPS/`,
`kansas/`, and `prop99/` draw layouts documented in `prepare.py`.

To independently regenerate each registered tabular mask and compare it with
the frozen one:

```bash
python -m experiments.empirical.tabular.prepare_masks \
  --data experiments/data/tabular --output experiments/data/tabular-regenerated
```

It uses the same complete matrices, seeds and mechanism code. A mismatch fails
explicitly. No-query/no-context masks do not acquire artificial zero errors.

## Data and code permissions

OpenML/UCI datasets, GroupLens, Netflix, the causal source panels and released
score matrices retain their respective access and redistribution terms. A
checksum or successful download does not grant redistribution permission.
Review those terms before publishing the portable archive. No credentials,
signed download links, participant identifiers or model weights belong in it.

Extracted baseline/probe algorithm sources are listed in `provenance.json`.
CausalPFN benchmark wrappers retain their upstream MIT license in
`empirical/causal/wrappers/LICENSE`; the benchmark-selection license is in
`empirical/llm/LICENSE`. Other third-party packages are installed,
not vendored, through their published distributions.
