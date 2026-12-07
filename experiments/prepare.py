"""Export result-free, checksummed, portable inputs from the original evaluation archives."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from .common import arrays, input_path, read_json, sha256, write_json


class Bundle:
    def __init__(self, output, suite):
        self.root = output.resolve()
        if self.root.exists():
            raise FileExistsError('Choose a new bundle directory; never overwrite frozen inputs')
        self.root.mkdir(parents=True)
        self.manifest = dict(version=1, suite=suite, files={}, cases=[])

    def copy(self, source, name, expected=None):
        digest = sha256(source)
        if expected is not None and digest != expected:
            raise ValueError(f'Original input changed: {source}')
        destination = input_path(self.root, name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and sha256(destination) != digest:
            raise ValueError(f'Conflicting input: {name}')
        if not destination.exists():
            shutil.copyfile(source, destination)
        self.manifest['files'][name] = digest
        return name

    def finish(self):
        identifiers = [case['case_id'] for case in self.manifest['cases']]
        if not identifiers or len(set(identifiers)) != len(identifiers):
            raise ValueError('Empty or duplicate case inventory')
        write_json(self.root / 'manifest.json', self.manifest)
        print(f"Prepared {len(identifiers)} cases in {self.root}")


def tabular(args):
    bundle = Bundle(args.output, 'tabular')
    records = {}
    exclusions = {}
    for campaign in args.campaigns:
        manifest = read_json(campaign / 'manifest.json')
        for original in manifest['cases']:
            if original['suite'] not in args.suites:
                continue
            case = {key: original[key] for key in ('case_id', 'suite', 'dataset', 'pattern',
                    'pattern_label', 'family', 'repeat', 'missingness', 'mask_seed', 'deterministic')}
            truth = f"truth/{case['suite']}/{case['dataset']}.npy"
            case['truth'] = bundle.copy(original['truth_path'], truth, original['truth_sha256'])
            mask_path = campaign / 'masks' / (case['case_id'] + '.npz')
            mask_record = read_json(mask_path.with_suffix('.json'))
            case['mask'] = bundle.copy(mask_path, 'masks/' + case['case_id'] + '.npz', mask_record['mask_sha256'])
            packed = arrays(mask_path)
            count = int(np.unpackbits(packed['packed'], count=int(np.prod(packed['shape']))).sum())
            if count == 0 or count == int(np.prod(packed['shape'])):
                exclusions[case['case_id']] = dict(case=case, reason='no_queries' if count == 0 else 'no_context')
                continue
            if case['case_id'] in records and records[case['case_id']] != case:
                raise ValueError('Conflicting duplicate mask registration')
            records[case['case_id']] = case
    bundle.manifest['cases'] = list(records.values())
    bundle.manifest['excluded_cases'] = list(exclusions.values())
    bundle.manifest['protocol'] = dict(repeats=5, deterministic_repeats=1, inference_seed=42,
        masks='missbench_families_rate_controlled_v1', scaling='observed columns before inference',
        scoring='masked-truth column SD; see empirical/tabular/metrics.py',
        exclusions='Only eligible frozen cases are exported; no empty-query masks or invented scores')
    bundle.finish()


def recsys(args):
    bundle = Bundle(args.output, 'recsys')
    for dataset, source in (('100K', args.movielens), ('netflix', args.netflix)):
        case = dict(case_id=dataset, dataset=dataset, split=bundle.copy(source, dataset + '/split.npz'))
        bundle.manifest['cases'].append(case)
    bundle.manifest['protocol'] = dict(split='Frozen Cornac seed123 80/20; training IDs/order preserved',
        normalization='30-iteration two-way ridge biases (3), global residual SD, shrunken user scales (20)',
        context=[2000, 1000], clipping='Training rating range after overlap averaging',
        scores='Equal test-user mean RMSE and MAE, not pooled rating RMSE')
    bundle.finish()


def causal(args):
    bundle = Bundle(args.output, 'causal')
    designs = [(f'CPS/causal_eval/{outcome}_{treatment}', 'CPS', 200, 1)
               for outcome in ('hours', 'log_wage', 'urate')
               for treatment in ('abort_ban', 'min_wage', 'open_carry')]
    designs += [('kansas/causal_eval/kansas_factor_r3_200', 'Kansas', 200, 0),
                ('prop99/causal_eval/ca_simul', 'California smoking', 500, 0),
                ('prop99/causal_eval/ca_stagg', 'California smoking', 500, 0)]
    for design, family, count, first in designs:
        for index in range(first, first + count):
            identifier = f'{design}/draw_{index:04d}'
            case = dict(case_id=identifier, family=family, design=design, draw=index)
            for filename in ('true.npy', 'observed.npy', 'treatment_mask.npy', 'metadata.json'):
                case[filename.split('.')[0]] = bundle.copy(args.benchmark / identifier / filename,
                                                          identifier + '/' + filename)
            bundle.manifest['cases'].append(case)
    bundle.manifest['protocol'] = dict(orientation='standard only', draws=3000,
        scoring='Treated-block RMSE/MAE and absolute placebo ATT error; equal design weights',
        staggered_baseline='Uses first treated time and one set of weights, as in original code; not cohort SDID')
    bundle.finish()


def llm(args):
    bundle = Bundle(args.output, 'llm')
    for dataset in ('mteb', 'mmlu', 'merged', 'benchpress'):
        matrix = bundle.copy(args.matrices / (dataset + '.matrix.npz'), dataset + '/matrix.npz')
        for fold in range(10):
            source = args.frozen / dataset / f'fold_{fold:02d}.npz'
            destination = f'{dataset}/fold_{fold:02d}.npz'
            if args.frozen:
                bundle.copy(source, destination)
            for selection in ('entropy', 'mi', 'random'):
                for budget in range(1, 16):
                    bundle.manifest['cases'].append(dict(case_id=f'{dataset}/fold_{fold:02d}/{selection}_{budget:02d}',
                        dataset=dataset, fold=fold, selection=selection, budget=budget, matrix=matrix, frozen=destination))
    bundle.manifest['protocol'] = dict(folds=10, seed=42, context_rows=3800, batch_rows=200,
        scoring='Clip standardized predictions/targets to [-10,10]; R2=1-SSE/sum(z_target^2)',
        selection='Identical frozen context-only task orders for every method')
    bundle.finish()


def verify(args):
    manifest = read_json(args.data / 'manifest.json')
    for relative, expected in manifest['files'].items():
        if sha256(input_path(args.data, relative)) != expected:
            raise ValueError(f'Bundle checksum mismatch: {relative}')
    print(f"Verified {len(manifest['files'])} input files, {len(manifest['cases'])} cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('tabular', 'recsys', 'causal', 'llm'):
        command = commands.add_parser(name)
        command.add_argument('--output', type=Path, required=True)
        command.set_defaults(function=globals()[name])
        if name == 'tabular':
            command.add_argument('--campaigns', type=Path, nargs='+', required=True)
            command.add_argument('--suites', nargs='+', choices=['missbench', 'uci'], default=['missbench', 'uci'])
        elif name == 'recsys':
            command.add_argument('--movielens', type=Path, required=True, help='Frozen MovieLens100K split.npz')
            command.add_argument('--netflix', type=Path, required=True, help='Frozen Netflix-small split.npz')
        elif name == 'causal':
            command.add_argument('--benchmark', type=Path, required=True, help='Root containing CPS, kansas, prop99')
        else:
            command.add_argument('--matrices', type=Path, required=True)
            command.add_argument('--frozen', type=Path, required=True)
    command = commands.add_parser('verify')
    command.add_argument('--data', type=Path, required=True)
    command.set_defaults(function=verify)
    args = parser.parse_args()
    args.function(args)


if __name__ == '__main__':
    main()
