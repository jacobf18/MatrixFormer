"""Reproduce the fixed-rank-ratio CLS linear probes, including the original matrix seeds."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd

from experiments.common import Run, load_model, read_json, seed_everything, sha256, write_json
from experiments.synthetic.representations import layers
from .probe import readout_r2


def generate(size, rank, seed):
    generator = np.random.default_rng(10_000_003 * seed + 7919 * rank + size * 31 + size)
    row_factors = generator.standard_normal((size, rank))
    column_factors = generator.standard_normal((size, rank))
    truth = row_factors @ column_factors.T
    truth = truth / truth.std()
    generator.standard_normal(truth.shape)
    observed = generator.random(truth.shape) < .4
    return np.where(observed, truth, np.nan), row_factors, column_factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--precision', choices=['float32', 'amp_bfloat16'], default='float32')
    parser.add_argument('--checkpoint', type=Path, help='Paper latent-factor figure uses the archived checkpoint; see README')
    parser.add_argument('--checkpoint-release', choices=['paper', 'current'], default='paper',
                        help='Paper pins the weights used for this published probe; current is a new-model experiment')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--retry-failed', action='store_true')
    args = parser.parse_args()
    if args.checkpoint is None and args.checkpoint_release == 'paper':
        from huggingface_hub import hf_hub_download

        revision = '9c24f63ce5973b1a7fd694485b20ab4d6973be17'
        args.checkpoint = Path(hf_hub_download('Tabimpute/TabImpute', 'matrixformer/best_validation_checkpoint.pth', revision=revision))
        args.config = Path(hf_hub_download('Tabimpute/TabImpute', 'matrixformer/config.json', revision=revision))
        if sha256(args.checkpoint) != '0d0ecb1c61be86e63a2b959004f858fd9ab80fbc71e934fed439eac0c1039f49':
            raise ValueError('Published probe checkpoint checksum mismatch')
    args.methods = ['matrixformer']
    cases = [dict(case_id=f'ratio_{divisor}/size_{size}/seed_{seed}', size=size, rank=size // divisor,
                  ratio=f'1/{divisor}', seed=seed)
             for divisor, sizes in ((64, (128, 256, 512)), (32, (64, 128, 256)), (16, (64, 128, 256)))
             for size in sizes for seed in range(10)]
    args.data = args.output / 'inputs'
    args.data.mkdir(parents=True, exist_ok=True)
    write_json(args.data / 'manifest.json', dict(cases=cases, folds=8, observed_fraction=.4,
               target='Rows: U; columns: V divided by observed column SD',
               scaling='Original transductive feature standardization; RidgeCV fits only training-fold targets'))
    run = Run(args, cases)
    seed_everything(42)
    model = load_model(args)
    special = model._model.model.feature_encoder.num_cls
    for case in run.cases:
        if run.done(case, 'matrixformer'):
            continue
        with run.case(case, 'matrixformer'):
            started = time.perf_counter()
            context, row_factors, column_factors = generate(case['size'], case['rank'], case['seed'])
            layer_scores = []
            examples = {}
            for layer, grid, scales in layers(model, context):
                features = dict(row=grid[special:, :special].reshape(case['size'], -1).numpy(),
                                column=grid[:special, special:].permute(1, 0, 2).reshape(case['size'], -1).numpy())
                for axis, target in (('row', row_factors), ('column', column_factors / scales[:, None])):
                    mean, worst, prediction = readout_r2(features[axis], target, return_predictions=True)
                    layer_scores.append(dict(layer=layer, axis=axis, r2=mean if np.isfinite(mean) else 0.,
                                             r2_min=worst if np.isfinite(worst) else None))
                    if case['seed'] == 0 and case['ratio'] == '1/64' and layer in (0, 2, 4, 6, 8):
                        examples[f'{axis}_target'] = (target - target.mean(0)) / target.std(0)
                        examples[f'{axis}_decoded_layer{layer}'] = (prediction - target.mean(0)) / target.std(0)
            run.save(case, 'matrixformer', dict(layers=layer_scores), started, context=context,
                     row_factors=row_factors, column_factors=column_factors, **examples)
    records = [read_json(path) for path in (args.output / 'records').rglob('matrixformer.json')]
    rows = [{**record['case'], **score} for record in records if record['status'] == 'ok'
            for score in record['scores']['layers']]
    pd.DataFrame(rows).to_csv(args.output / 'r2_by_layer.csv', index=False)
    run.finish()
    from .plot import render

    render(args.output)


if __name__ == '__main__':
    main()
