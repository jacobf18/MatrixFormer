"""Aggregate checked predictions with benchmark-specific independent sampling units."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from seaborn.algorithms import bootstrap

from .common import ROOT, arrays, read_json, sha256, verified_path, write_json
from .empirical.tabular.metrics import score_predictions
from .empirical.causal.metrics import compute_metrics
from .empirical.recsys.run import per_user
from .empirical.llm.metrics import score_standardized


def bounds(values, replicates=1000):
    values = np.asarray(values, dtype=float)
    if len(values) < 2 or not np.isfinite(values).all():
        return None, None
    draws = bootstrap(values, func=np.mean, n_boot=replicates, seed=0)
    return tuple(map(float, np.percentile(draws, [2.5, 97.5])))


def summarize(frame, keys, metric, unit, replicates=1000):
    rows = []
    for labels, group in frame.groupby(keys, sort=True):
        if not isinstance(labels, tuple):
            labels = (labels,)
        values = group[metric].to_numpy()
        lower, upper = bounds(values, replicates)
        rows.append(dict(zip(keys, labels), metric=metric, value=float(values.mean()),
                         ci_low=lower, ci_high=upper, units=len(values), unit=unit))
    return rows


def rescore(suite, case, saved, data, manifest):
    if suite == 'tabular':
        truth = np.load(verified_path(data, case['truth'], manifest['files']), allow_pickle=False).astype(np.float64)
        mask_data = arrays(verified_path(data, case['mask'], manifest['files']))
        mask = np.unpackbits(mask_data['packed'])[:truth.size].astype(bool).reshape(truth.shape)
        missing = np.where(mask, np.nan, truth)
        np.testing.assert_array_equal(saved['prediction'][~mask], truth[~mask])
        return score_predictions(truth, saved['prediction'], missing, case['suite'])
    if suite == 'causal':
        truth = np.load(verified_path(data, case['true'], manifest['files']), allow_pickle=False)
        mask = np.load(verified_path(data, case['treatment_mask'], manifest['files']), allow_pickle=False).astype(bool)
        np.testing.assert_array_equal(saved['prediction'][~mask], truth[~mask])
        scores = compute_metrics(truth, saved['prediction'], mask)
        if 'effect_prediction' in saved:
            effects = compute_metrics(truth, saved['effect_prediction'], mask)
            scores.update({key: effects[key] for key in ('tau_hat', 'tau_sq_error', 'tau_abs_error')})
        return scores
    if suite == 'llm':
        from .empirical.llm.run import setting_inputs

        matrix = arrays(verified_path(data, case['matrix'], manifest['files']))
        frozen = arrays(verified_path(data, case['frozen'], manifest['files']))
        unused, unused, query, target = setting_inputs(matrix, frozen, case['selection'], case['budget'])
        np.testing.assert_array_equal(saved['target'], target)
        np.testing.assert_array_equal(saved['query_rows'], np.where(query)[0])
        np.testing.assert_array_equal(saved['query_columns'], np.where(query)[1])
        return score_standardized(target, saved['prediction'])
    split = arrays(verified_path(data, case['split'], manifest['files']))
    scores = per_user(split['test_users'], split['test_ratings'], saved['prediction'])
    for key in scores:
        np.testing.assert_array_equal(scores[key], saved[key])
    return dict(RMSE=float(scores['RMSE'].mean()), MAE=float(scores['MAE'].mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rates', nargs='+', type=float, help='Tabular-only rate subset; default all registered rates')
    parser.add_argument('--datasets', nargs='+', help='Dataset subset; use the same subset for every compared method')
    parser.add_argument('--selections', nargs='+', choices=['entropy', 'mi', 'random'])
    parser.add_argument('--budgets', nargs='+', type=int)
    args = parser.parse_args()
    manifest = read_json(args.data / 'manifest.json')
    suite = manifest['suite']
    cases = {case['case_id']: case for case in manifest['cases']
             if (not args.rates or case.get('missingness') in args.rates)
             and (not args.datasets or case.get('dataset') in args.datasets)
             and (not args.selections or case.get('selection') in args.selections)
             and (not args.budgets or case.get('budget') in args.budgets)}
    if not cases:
        raise ValueError('No cases to summarize')
    found, scores, user_rows, signatures = {}, [], [], {}
    for output in args.runs:
        identity = read_json(output / 'run.json')
        if identity['data_sha256'] != sha256(args.data / 'manifest.json'):
            raise ValueError('Runs do not use the same data manifest')
        options = {key: value for key, value in identity['options'].items()
                   if key not in ('shards', 'shard_index', 'limit', 'methods', 'rates', 'suite', 'timeout_seconds',
                                  'datasets', 'selections', 'budgets')}
        signature = dict(options=options, checkpoint=identity['checkpoint_sha256'],
                         config=identity['config_sha256'], sources=identity['source_sha256'], environment=identity['environment'])
        for method in identity['options']['methods']:
            if method in signatures and signatures[method] != signature:
                raise ValueError(f'Different recipes/environments/checkpoints for {method}')
            signatures[method] = signature
        for path in (output / 'records').rglob('*.json'):
            record = read_json(path)
            case, method = record['case'], record['method']
            if method not in identity['options']['methods']:
                raise ValueError('Unregistered method in result record')
            if case['case_id'] not in cases:
                continue
            if case != cases[case['case_id']]:
                raise ValueError('Result case metadata differs from bundle')
            key = case['case_id'], method
            if key in found:
                raise ValueError(f'Duplicate result across shards: {key}')
            if record['run_sha256'] != sha256(output / 'run.json'):
                raise ValueError('Stale or mismatched run record')
            found[key] = record['status']
            if record['status'] != 'ok':
                continue
            saved = arrays(verified_path(output, record['prediction'], {record['prediction']: record['prediction_sha256']}))
            recomputed = rescore(suite, case, saved, args.data, manifest)
            if recomputed != record['scores']:
                raise ValueError('Saved scores disagree with independently rescored predictions')
            scores.append(dict(**case, method=method, **recomputed))
            if suite == 'recsys':
                user_rows.extend(dict(dataset=case['dataset'], method=method, user=int(user), RMSE=float(rmse), MAE=float(mae))
                                 for user, rmse, mae in zip(saved['users'], saved['RMSE'], saved['MAE']))
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(scores)
    frame.to_csv(args.output / 'per_case.csv', index=False)
    methods = sorted(signatures)
    coverage, complete = [], set()
    domains = sorted({case.get('suite', suite) for case in cases.values()})
    for method in methods:
        for domain in domains:
            selected = [case for case in cases.values() if case.get('suite', suite) == domain]
            statuses = [found.get((case['case_id'], method), 'pending') for case in selected]
            valid = all(status == 'ok' for status in statuses)
            coverage.append(dict(method=method, suite=domain, expected=len(selected),
                                 successful=statuses.count('ok'), pending=statuses.count('pending'),
                                 failed=statuses.count('failed'), complete=valid))
            if valid:
                complete.add((domain, method))
    pd.DataFrame(coverage).to_csv(args.output / 'coverage.csv', index=False)
    summary = []
    if not frame.empty:
        frame = frame[[((row.get('suite', suite), row['method']) in complete) for row in scores]]
    if not frame.empty and suite == 'tabular':
        pattern = frame.groupby(['suite', 'dataset', 'pattern', 'family', 'method', 'missingness']).nrmse_original.mean()
        pattern = pattern.groupby(['suite', 'dataset', 'pattern', 'family', 'method']).mean().rename('nrmse').reset_index()
        overall = pattern.groupby(['suite', 'dataset', 'method']).nrmse.mean().reset_index().assign(panel='Overall')
        family = pattern.groupby(['suite', 'dataset', 'method', 'family']).nrmse.mean().reset_index().rename(columns={'family': 'panel'})
        units = pd.concat([overall, family, pattern.rename(columns={'pattern': 'panel'})], ignore_index=True)
        units.to_csv(args.output / 'per_dataset.csv', index=False)
        summary = summarize(units, ['suite', 'method', 'panel'], 'nrmse', 'dataset')
    elif not frame.empty and suite == 'recsys':
        units = pd.DataFrame(user_rows)
        units = units[units.method.isin(frame.method.unique())]
        units.to_csv(args.output / 'per_user.csv', index=False)
        for metric in ('RMSE', 'MAE'):
            summary.extend(summarize(units, ['dataset', 'method'], metric, 'test_user'))
    elif not frame.empty and suite == 'causal':
        reference = read_json(ROOT / 'empirical/causal/reference_scale.json')['cases']
        for metric in ('treated_block_rmse', 'tau_abs_error'):
            normalized = []
            for record in frame.to_dict('records'):
                limits = reference[record['case_id']][metric]
                width = limits['high'] - limits['low']
                if width <= 0:
                    raise ValueError('Undefined fixed-reference causal scoring range')
                normalized.append((record[metric] - limits['low']) / width)
            frame['normalized_' + metric] = normalized
        frame.to_csv(args.output / 'per_draw.csv', index=False)
        for (family, method), group in frame.groupby(['family', 'method']):
            for metric in ('treated_block_rmse', 'tau_abs_error',
                           'normalized_treated_block_rmse', 'normalized_tau_abs_error'):
                designs = group.groupby('design')[metric].agg(['mean', 'sem', 'count'])
                mean = float(designs['mean'].mean())
                half = float(1.96 * np.sqrt(np.square(designs['sem']).sum()) / len(designs))
                summary.append(dict(dataset=family, method=method, metric=metric, value=mean,
                                    ci_low=mean-half, ci_high=mean+half, units=int(designs['count'].sum()), unit='draw_within_design'))
    elif not frame.empty and suite == 'llm':
        for metric in ('rmse', 'r2'):
            summary.extend(summarize(frame, ['dataset', 'selection', 'budget', 'method'], metric, 'fold', 10000))
    summary_frame = pd.DataFrame(summary) if summary else pd.DataFrame(columns=['method', 'metric', 'value', 'ci_low', 'ci_high'])
    summary_frame.to_csv(args.output / 'summary.csv', index=False)
    write_json(args.output / 'audit.json', dict(predictions_rescored=len(scores), summaries=len(summary),
               complete=bool(coverage) and all(row['complete'] for row in coverage),
               policy='No summary for methods missing any registered case in a suite; never silently drop failures',
               bootstrap_seed=0, rates=args.rates, datasets=args.datasets, selections=args.selections, budgets=args.budgets))
    print(f'Saved summary and explicit coverage to {args.output}')


if __name__ == '__main__':
    main()
