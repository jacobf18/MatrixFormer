"""Rebuild context-only task selections from the released score-matrix snapshots."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from experiments.common import arrays, read_json, save_arrays, write_json, sha256
from .cv_split import cv_folds, cv_train_val
from .covariance import estimate_corr
from .greedy_select import greedy_entropy, greedy_mi, random_select
from .metrics import target_mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--matrices', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reselect', action='store_true',
                        help='New experiment: recompute greedy orders instead of the paper task-order snapshot')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a new directory for regenerated folds')
    args.output.mkdir(parents=True)
    hashes = {}
    protocol = read_json(Path(__file__).with_name('task_orders.json'))
    for dataset in ('mteb', 'mmlu', 'merged', 'benchpress'):
        matrix_path = args.matrices / f'{dataset}.matrix.npz'
        matrix = arrays(matrix_path)
        scores, available = matrix['B'].astype(float), matrix['O'].astype(bool)
        folds = cv_folds(len(scores), 10, 42)
        for fold in range(10):
            train, test = cv_train_val(folds, fold, .1, len(scores), 42)
            context = train[np.random.default_rng(42).choice(len(train), 3800, replace=False)] if len(train) > 3800 else train
            correlation, mean, scale = estimate_corr(scores[context], available[context].astype(float))
            name = f'{dataset}/fold_{fold:02d}.npz'
            if args.reselect:
                orders = dict(entropy=greedy_entropy(correlation, 15)['selected'],
                              mi=greedy_mi(correlation, 15)['selected'],
                              random=random_select(correlation, 15, seed=(49, fold, 1000))['selected'])
            else:
                registered = protocol['folds'][name]
                for key, indices in (('train', train), ('test', test), ('context', context)):
                    if hashlib.sha256(indices.astype(np.int64).tobytes()).hexdigest() != registered['row_hashes'][key]:
                        raise ValueError(f'Row split differs from paper: {name}/{key}')
                orders = registered['orders']
            saved = dict(train=train, test=test, context=context, correlation=correlation, mean=mean, scale=scale)
            for method, order in orders.items():
                saved['order_' + method] = np.asarray(order, dtype=np.int64)
                for budget in range(1, 16):
                    saved[f'mask_{method}_{budget:02d}'] = target_mask(available[test], order[:budget])
            save_arrays(args.output / name, **saved)
            hashes[name] = sha256(args.output / name)
            print(name, flush=True)
    write_json(args.output / 'files.json', hashes)


if __name__ == '__main__':
    main()
