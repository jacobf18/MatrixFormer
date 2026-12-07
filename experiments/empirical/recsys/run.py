"""Frozen-split ratings evaluation with observed-only two-way/user-scale preprocessing."""

import time

import numpy as np
import torch

from matrixformer._inference import overlapping_spans
from experiments.common import Run, arrays, load_model, parser, read_json, seed_everything, verified_path


CONFIGS = {
    'MF': dict(k=10, max_iter=25, learning_rate=.01, lambda_reg=.02, use_bias=True, seed=123),
    'SVD': dict(k=10, max_iter=25, learning_rate=.01, lambda_reg=.02, seed=123),
    'PMF': dict(k=10, max_iter=100, learning_rate=.001, lambda_reg=.001, seed=123),
    'UserKNN': dict(k=20, similarity='pearson', mean_centered=True, seed=123),
    'ItemKNN': dict(k=20, similarity='pearson', mean_centered=True, seed=123),
    'SVDpp': dict(k=20, max_iter=20, learning_rate=.007, lambda_reg=.02, seed=123, cache_ratings=True),
}


def observed_matrix(split):
    shape = tuple(split['shape'])
    observed = np.full(shape, np.nan, dtype=np.float64)
    coordinates = []
    for subset in ('train', 'test'):
        users, items, ratings = (split[f'{subset}_{field}'] for field in ('users', 'items', 'ratings'))
        if users.ndim != 1 or users.shape != items.shape or users.shape != ratings.shape or not len(users):
            raise ValueError('Invalid rating vectors')
        if not np.isfinite(ratings).all() or not ((users >= 0) & (users < shape[0]) & (items >= 0) & (items < shape[1])).all():
            raise ValueError('Invalid rating coordinates')
        indices = users * shape[1] + items
        if len(np.unique(indices)) != len(indices):
            raise ValueError('Duplicate ratings')
        coordinates.append(indices)
    if np.intersect1d(*coordinates).size:
        raise ValueError('Train/test leakage')
    observed[split['train_users'], split['train_items']] = split['train_ratings']
    return observed


def normalize(observed):
    users, items = np.where(np.isfinite(observed))
    values = observed[users, items]
    mean = values.mean()
    row_counts = np.bincount(users, minlength=observed.shape[0])
    col_counts = np.bincount(items, minlength=observed.shape[1])
    row_bias = np.zeros(observed.shape[0])
    col_bias = np.zeros(observed.shape[1])
    for unused in range(30):
        row_bias = np.bincount(users, weights=values - mean - col_bias[items], minlength=observed.shape[0]) / (row_counts + 3)
        col_bias = np.bincount(items, weights=values - mean - row_bias[users], minlength=observed.shape[1]) / (col_counts + 3)
    residual = values - mean - row_bias[users] - col_bias[items]
    scale = np.std(residual)
    scale = scale if scale > 1e-4 else 1.
    residual = torch.from_numpy(residual / scale)
    indices = torch.from_numpy(users)
    counts = torch.from_numpy(row_counts).to(residual.dtype)
    sums = residual.new_zeros(len(row_counts)).scatter_add(0, indices, residual)
    squares = residual.new_zeros(len(row_counts)).scatter_add(0, indices, residual.square())
    centered = (squares - sums.square() / counts.clamp_min(1)).clamp_min(0)
    row_scales = ((centered + 20) / ((counts - 1).clamp_min(0) + 20)).sqrt().clamp(.5, 2.).numpy()
    return mean + col_bias, scale, row_bias, row_scales


def predict(model, observed, users, items):
    means, scale, offsets, row_scales = normalize(observed)
    total = np.zeros(len(users), dtype=np.float64)
    counts = np.zeros(len(users), dtype=np.uint8)
    for row_start, row_stop in overlapping_spans(observed.shape[0], 2000):
        for col_start, col_stop in overlapping_spans(observed.shape[1], 1000):
            selected = (users >= row_start) & (users < row_stop) & (items >= col_start) & (items < col_stop)
            if not selected.any():
                continue
            block = observed[row_start:row_stop, col_start:col_stop]
            normalized = ((block - offsets[row_start:row_stop, None] - means[col_start:col_stop]) / scale
                          / row_scales[row_start:row_stop, None])
            values = torch.tensor(normalized, dtype=torch.float32, device=model._model.device).unsqueeze(0)
            raw = model._model.predict(values)[0].cpu().numpy()
            raw = raw * row_scales[row_start:row_stop, None] * scale + means[col_start:col_stop] + offsets[row_start:row_stop, None]
            total[selected] += raw[users[selected] - row_start, items[selected] - col_start]
            counts[selected] += 1
    if (counts == 0).any():
        raise ValueError('Uncovered test ratings')
    return np.clip(total / counts, np.nanmin(observed), np.nanmax(observed))


def per_user(users, target, prediction):
    unique, indices = np.unique(users, return_inverse=True)
    counts = np.bincount(indices)
    error = prediction.astype(float) - target
    rmse = np.sqrt(np.bincount(indices, weights=error**2) / counts)
    mae = np.bincount(indices, weights=np.abs(error)) / counts
    return dict(users=unique, RMSE=rmse, MAE=mae)


def main():
    args = parser(__doc__, ['matrixformer', *CONFIGS]).parse_args()
    manifest = read_json(args.data / 'manifest.json')
    run = Run(args, manifest['cases'])
    torch.backends.cuda.enable_cudnn_sdp(False)
    seed_everything(42)
    model = load_model(args) if 'matrixformer' in args.methods else None
    for case in run.cases:
        for method in args.methods:
            if run.done(case, method):
                continue
            with run.case(case, method):
                path = verified_path(args.data, case['split'], manifest['files'])
                split = arrays(path)
                observed = observed_matrix(split)
                users, items, target = (split['test_' + name] for name in ('users', 'items', 'ratings'))
                started = time.perf_counter()
                if method == 'matrixformer':
                    prediction = predict(model, observed, users, items)
                else:
                    import cornac
                    from .reference import frozen_datasets

                    train, unused = frozen_datasets(path)
                    if method == 'SVDpp':
                        from .svdpp import SVDpp

                        estimator = SVDpp(**CONFIGS[method], verbose=False)
                    else:
                        estimator = getattr(cornac.models, method)(**CONFIGS[method], verbose=False)
                    estimator.fit(train)
                    prediction = np.array([estimator.rate(int(user), int(item)) for user, item in zip(users, items)])
                if prediction.shape != target.shape or not np.isfinite(prediction).all():
                    raise ValueError('Invalid rating predictions')
                scores = per_user(users, target, prediction)
                run.save(case, method, dict(RMSE=float(scores['RMSE'].mean()), MAE=float(scores['MAE'].mean())),
                         started, prediction=prediction, target=target, **scores)
    run.finish()


if __name__ == '__main__':
    main()
