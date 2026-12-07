"""Evaluate all requested imputers on the same frozen eligible MissBench/UCI masks."""

import time

import numpy as np
import pandas as pd

from experiments.common import Run, arrays, load_model, parser, read_json, seed_everything, verified_path
from .baseline_helpers import observed_standardize, mice_forest, bound_miwae_inference
from .metrics import score_predictions


METHODS = ['matrixformer', 'missforest', 'knn', 'hyperimpute', 'mice', 'ice',
           'softimpute', 'miwae', 'gain', 'notmiwae']


def impute(method, missing, seed=42, model=None, device='cpu'):
    seed_everything(seed)
    normalized, center, scale = observed_standardize(missing)
    normalized[:, np.isnan(normalized).all(axis=0)] = 0.
    if method == 'matrixformer':
        result = model.impute(normalized.copy())
    elif method == 'knn':
        from sklearn.impute import KNNImputer

        result = KNNImputer(n_neighbors=5, keep_empty_features=True).fit_transform(normalized)
    elif method == 'mice':
        result = mice_forest(normalized, seed)
    elif method == 'notmiwae':
        from .notmiwae import NotMIWAEImputer

        result = NotMIWAEImputer(device=device, missing_process='selfmasking', seed=seed).fit_transform(normalized)
    else:
        from hyperimpute.plugins.imputers import Imputers

        normalized[np.isnan(normalized).all(axis=1)] = 0.
        estimator = Imputers().get(method, random_state=seed)
        if method == 'miwae':
            estimator = bound_miwae_inference(estimator)
        result = estimator.fit_transform(pd.DataFrame(normalized)).to_numpy()
    result = np.asarray(result, dtype=np.float64)
    if result.shape != missing.shape or not np.isfinite(result).all():
        raise ValueError('Nonfinite or shape-changing baseline result')
    result = result * scale + center
    result[np.isfinite(missing)] = missing[np.isfinite(missing)]
    return result


def main():
    options = parser(__doc__, METHODS)
    options.add_argument('--suite', choices=['missbench', 'uci'])
    options.add_argument('--rates', nargs='+', type=float)
    args = options.parse_args()
    manifest = read_json(args.data / 'manifest.json')
    cases = [case for case in manifest['cases'] if (not args.suite or case['suite'] == args.suite)
             and (not args.rates or case['missingness'] in args.rates)]
    if not cases:
        raise ValueError('No cases match filters')
    run = Run(args, cases)
    model = load_model(args) if 'matrixformer' in args.methods else None
    for case in run.cases:
        for method in args.methods:
            if run.done(case, method):
                continue
            with run.case(case, method):
                truth = np.load(verified_path(args.data, case['truth'], manifest['files']), allow_pickle=False).astype(np.float64)
                saved = arrays(verified_path(args.data, case['mask'], manifest['files']))
                mask = np.unpackbits(saved['packed'])[:truth.size].astype(bool).reshape(tuple(saved['shape']))
                if mask.shape != truth.shape or not mask.any() or mask.all():
                    raise ValueError('Ineligible mask; cannot score an empty/full held-out set')
                missing = np.where(mask, np.nan, truth)
                started = time.perf_counter()
                prediction = impute(method, missing, model=model, device=args.device)
                scores = score_predictions(truth, prediction, missing, case['suite'])
                if not scores['nrmse_scored_columns']:
                    raise ValueError('No scorable columns; never report zero for an undefined metric')
                run.save(case, method, scores, started, prediction=prediction)
    run.finish()


if __name__ == '__main__':
    main()
