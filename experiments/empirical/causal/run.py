"""Re-evaluate frozen CPS, Kansas and California-smoking placebo draws."""

import time
import warnings

import numpy as np
import pandas as pd

from experiments.common import Run, load_model, parser, read_json, seed_everything, verified_path
from .metrics import compute_metrics
from .estimators import infer_treated_geometry, long_format, run_estimator, reconstruct_counterfactual


METHODS = ['matrixformer', 'sdid', 'sc', 'did', 'softimpute', 'knn', 'hyperimpute', 'T-learner', 'CausalPFN']


def complete(method, observed, model=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        means, scales = np.nanmean(observed, axis=0), np.nanstd(observed, axis=0)
    means = np.where(np.isnan(means), 0., means)
    scales = np.where((scales == 0) | np.isnan(scales), 1., scales)
    normalized = (observed - means) / scales
    if method == 'matrixformer':
        prediction = model.impute(normalized.copy())
    elif method == 'knn':
        from sklearn.impute import KNNImputer

        normalized[:, np.isnan(normalized).all(axis=0)] = 0.
        prediction = KNNImputer(n_neighbors=5).fit_transform(normalized)
    else:
        from hyperimpute.plugins.imputers import Imputers

        normalized[:, np.isnan(normalized).all(axis=0)] = 0.
        empty_rows = np.isnan(normalized).all(axis=1)
        normalized[empty_rows] = np.nan_to_num(np.nanmean(normalized, axis=0), nan=0.)
        prediction = Imputers().get(method, random_state=0).fit_transform(pd.DataFrame(normalized)).to_numpy()
    prediction = (prediction.astype(np.float32) * scales + means).astype(np.float32)
    prediction[np.isfinite(observed)] = observed[np.isfinite(observed)]
    return prediction


def main():
    args = parser(__doc__, METHODS).parse_args()
    manifest = read_json(args.data / 'manifest.json')
    run = Run(args, manifest['cases'])
    seed_everything(42)
    model = load_model(args, max_rows=None, max_cols=None) if 'matrixformer' in args.methods else None
    for case in run.cases:
        for method in args.methods:
            if run.done(case, method):
                continue
            with run.case(case, method):
                truth, observed, mask = [np.load(verified_path(args.data, case[field], manifest['files']), allow_pickle=False)
                                         for field in ('true', 'observed', 'treatment_mask')]
                mask = mask.astype(bool)
                if mask.shape != truth.shape or not np.array_equal(mask, np.isnan(observed)) or not mask.any() or mask.all():
                    raise ValueError('Invalid treatment block')
                if not np.isfinite(truth).all() or not np.array_equal(truth[~mask], observed[~mask]):
                    raise ValueError('Truth/context mismatch')
                started = time.perf_counter()
                if method in ('T-learner', 'CausalPFN'):
                    from .cate import complete as complete_cate

                    predictions = complete_cate(method, observed, truth, mask, case, args.device)
                    scores = compute_metrics(truth, predictions['mu0'], mask)
                    effects = compute_metrics(truth, predictions['effect'], mask)
                    scores.update({key: effects[key] for key in ('tau_hat', 'tau_sq_error', 'tau_abs_error')})
                    run.save(case, method, scores, started, prediction=predictions['mu0'], effect_prediction=predictions['effect'])
                    continue
                if method in ('sdid', 'sc', 'did'):
                    treated, first_post = infer_treated_geometry(mask)
                    frame = long_format(truth.astype(float), mask, treated, first_post)
                    unused, omega, temporal = run_estimator(frame, {'sdid': {}, 'sc': {'synth': True}, 'did': {'did': True}}[method])
                    prediction = reconstruct_counterfactual(observed, mask, treated, first_post, omega, temporal)
                    prediction[~mask] = observed[~mask]
                else:
                    prediction = complete(method, observed, model)
                if prediction.shape != truth.shape or not np.isfinite(prediction).all():
                    raise ValueError('Invalid causal completion')
                run.save(case, method, compute_metrics(truth, prediction, mask), started, prediction=prediction)
    run.finish()


if __name__ == '__main__':
    main()
