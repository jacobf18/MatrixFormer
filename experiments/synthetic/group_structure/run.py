"""One seed-zero 64x64 matrix with four row groups; no averaging over simulations."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.common import Run, load_model, save_arrays, seed_everything, write_json
from experiments.synthetic.representations import layers
from .clustering import fit_clusters, cluster_metrics


CASE = dict(case_id='row_profiles_seed0_noise025_observed040', rows=64, columns=64,
            row_groups=4, seed=0, noise=.25, observed_fraction=.4)


def generate():
    generator = np.random.default_rng(CASE['seed'])
    profiles = generator.normal(size=(4, 64))
    labels = generator.permutation(np.repeat(np.arange(4), 16))
    signal = profiles[labels]
    noise = generator.normal(size=signal.shape)
    truth = (signal + .25 * noise).astype(np.float32)
    observed = np.zeros(truth.size, dtype=bool)
    observed[generator.permutation(truth.size)[:round(.4 * truth.size)]] = True
    observed = observed.reshape(truth.shape)
    return dict(profiles=profiles, row_labels=labels, signal=signal, noise=noise, truth=truth,
                observed=observed, context=np.where(observed, truth, np.nan))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--precision', choices=['float32', 'amp_bfloat16'], default='amp_bfloat16')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    args.data = args.output / 'inputs'
    args.data.mkdir(parents=True, exist_ok=True)
    write_json(args.data / 'manifest.json', CASE)
    args.methods, args.shards, args.shard_index, args.limit = ['matrixformer'], 1, 0, None
    run = Run(args, [CASE])
    if not run.done(CASE, 'matrixformer'):
        seed_everything(42)
        model = load_model(args)
        special = model._model.model.feature_encoder.num_cls
        data = generate()
        save_arrays(args.data / 'matrix.npz', **data)
        rows, points, features = [], [], {}
        started = time.perf_counter()
        for layer, grid, unused in layers(model, data['context']):
            pooled = grid[special:, special:].mean(1).numpy()
            labels, projection, variance = fit_clusters(pooled)
            scores = cluster_metrics(pooled, labels, data['row_labels'])
            rows.append(dict(layer=layer, **scores))
            features[f'layer_{layer}'] = pooled
            features[f'assignments_{layer}'] = labels
            for index, (group, point) in enumerate(zip(data['row_labels'], projection)):
                points.append(dict(layer=layer, row=index, group=int(group), pc1=point[0], pc2=point[1], ari=scores['ari']))
        pd.DataFrame(rows).to_csv(args.output / 'metrics.csv', index=False)
        pd.DataFrame(points).to_csv(args.output / 'plot_points.csv', index=False)
        run.save(CASE, 'matrixformer', dict(initial_ari=rows[0]['ari'], final_ari=rows[-1]['ari']), started, **features)
    run.finish()
    from .plot import render

    render(args.output)


if __name__ == '__main__':
    main()
