"""Acquire public RecSys/LLM inputs and verify their frozen paper identities."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from urllib.request import urlretrieve

import numpy as np

from . import prepare
from .common import ROOT, read_json, save_arrays, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('suite', choices=['recsys', 'llm'])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    catalog = read_json(ROOT / 'data_catalog.json')['suites'][args.suite]
    with tempfile.TemporaryDirectory(prefix='matrixformer-inputs-') as folder:
        folder = Path(folder)
        if args.suite == 'recsys':
            import cornac
            from cornac.eval_methods import RatioSplit

            paths = {}
            for dataset in ('100K', 'netflix'):
                feedback = (cornac.datasets.movielens.load_feedback(variant='100K') if dataset == '100K'
                            else cornac.datasets.netflix.load_feedback(variant='small'))
                split = RatioSplit(data=feedback, test_size=.2, rating_threshold=4., seed=123)
                saved = dict(shape=np.array([split.train_set.num_users, split.train_set.num_items], dtype=np.int64))
                for subset, ratings in (('train', split.train_set), ('test', split.test_set)):
                    for field, vector in zip(('users', 'items', 'ratings'), ratings.uir_tuple):
                        saved[subset + '_' + field] = np.asarray(vector, dtype=np.float64 if field == 'ratings' else np.int64)
                for field, expected in catalog['splits'][dataset].items():
                    value = saved[field]
                    if list(value.shape) != expected['shape'] or hashlib.sha256(value.tobytes()).hexdigest() != expected['sha256']:
                        raise ValueError(f'Upstream split/order differs from paper: {dataset}/{field}. Use the frozen bundle.')
                paths[dataset] = folder / (dataset + '.npz')
                save_arrays(paths[dataset], **saved)
            prepare.recsys(SimpleNamespace(output=args.output, movielens=paths['100K'], netflix=paths['netflix']))
        else:
            for dataset, expected in catalog['matrices'].items():
                path = folder / f'{dataset}.matrix.npz'
                url = f"https://raw.githubusercontent.com/smolix/benchmark-selection/{catalog['revision']}/data/{path.name}"
                urlretrieve(url, path)
                if sha256(path) != expected:
                    raise ValueError(f'LLM release matrix checksum mismatch: {dataset}')
            frozen = folder / 'frozen'
            subprocess.run([sys.executable, '-m', 'experiments.empirical.llm.prepare_folds',
                            '--matrices', str(folder), '--output', str(frozen)], check=True)
            prepare.llm(SimpleNamespace(output=args.output, matrices=folder, frozen=frozen))


if __name__ == '__main__':
    main()
