"""Frozen task selections, identical query support, no use of held-out scores in completion."""

import time

import numpy as np
import torch

from experiments.common import Run, arrays, load_model, parser, read_json, seed_everything, verified_path
from .metrics import visible_input, target_mask, score_standardized


def setting_inputs(matrix, frozen, selection, budget):
    scores, available = matrix['B'].astype(float), matrix['O'].astype(bool)
    context, test = frozen['context'], frozen['test']
    if np.intersect1d(context, test).size:
        raise ValueError('Context/test row overlap')
    selected = frozen['order_' + selection][:budget]
    query = target_mask(available[test], selected)
    np.testing.assert_array_equal(query, frozen[f'mask_{selection}_{budget:02d}'])
    context_input, test_input = visible_input(scores[context], available[context], scores[test], available[test], selected)
    if not query.any() or np.isfinite(test_input[query]).any():
        raise ValueError('Empty or leaked held-out query')
    target = ((scores[test] - frozen['mean']) / frozen['scale'])[query]
    return context_input, test_input, query, target


def predict(model, context, visible, query, frozen):
    prediction = np.empty_like(visible, dtype=float)
    for start in range(0, len(visible), 200):
        stop = min(start + 200, len(visible))
        batch = np.vstack([context, visible[start:stop]])
        prediction[start:stop] = model.impute(batch.copy(order='K'))[len(context):]
    return ((prediction - frozen['mean']) / frozen['scale'])[query]


def kernel_ridge(visible, query, frozen):
    standardized = np.clip((visible - frozen['mean']) / frozen['scale'], -10., 10.)
    prediction = np.zeros_like(visible, dtype=float)
    for row_index, row in enumerate(standardized):
        selected = np.flatnonzero(np.isfinite(row))
        if selected.size:
            gram = frozen['correlation'][np.ix_(selected, selected)] + .01 * np.eye(selected.size)
            prediction[row_index] = frozen['correlation'][:, selected] @ np.linalg.solve(gram, row[selected])
    return prediction[query]


def main():
    options = parser(__doc__, ['matrixformer', 'kernel_ridge', 'logit_ridge'])
    options.add_argument('--datasets', nargs='+', choices=['mteb', 'mmlu', 'merged', 'benchpress'])
    options.add_argument('--selections', nargs='+', choices=['entropy', 'mi', 'random'])
    options.add_argument('--budgets', nargs='+', type=int, choices=range(1, 16))
    args = options.parse_args()
    manifest = read_json(args.data / 'manifest.json')
    cases = [case for case in manifest['cases']
             if (not args.datasets or case['dataset'] in args.datasets)
             and (not args.selections or case['selection'] in args.selections)
             and (not args.budgets or case['budget'] in args.budgets)]
    if not cases:
        raise ValueError('No cases match filters')
    run = Run(args, cases)
    torch.backends.cuda.enable_cudnn_sdp(True)
    seed_everything(42)
    model = load_model(args, max_rows=None, max_cols=None) if 'matrixformer' in args.methods else None
    fitted_logit = {}
    for case in run.cases:
        for method in args.methods:
            if run.done(case, method):
                continue
            with run.case(case, method):
                matrix = arrays(verified_path(args.data, case['matrix'], manifest['files']))
                frozen = arrays(verified_path(args.data, case['frozen'], manifest['files']))
                context, visible, query, target = setting_inputs(matrix, frozen, case['selection'], case['budget'])
                started = time.perf_counter()
                if method == 'matrixformer':
                    prediction = predict(model, context, visible, query, frozen)
                elif method == 'kernel_ridge':
                    prediction = kernel_ridge(visible, query, frozen)
                else:
                    from . import logit

                    key = case['dataset'], case['fold']
                    if key not in fitted_logit:
                        fitted_logit[key] = logit.fit(matrix, frozen)
                    prediction = logit.predict(visible, query, frozen, fitted_logit[key])
                scores = score_standardized(target, prediction)
                run.save(case, method, scores, started, prediction=prediction, target=target,
                         query_rows=np.where(query)[0], query_columns=np.where(query)[1])
    run.finish()


if __name__ == '__main__':
    main()
