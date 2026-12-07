"""Original support and clipped standardized scoring."""
import numpy as np

def visible_input(context_scores, context_observed, test_scores, test_observed, selected):
    context = np.where(context_observed, context_scores, np.nan)
    visible = np.zeros_like(test_observed, dtype=bool)
    visible[:, selected] = test_observed[:, selected]
    return (context, np.where(visible, test_scores, np.nan))

def target_mask(observed, selected):
    mask = np.asarray(observed, dtype=bool).copy()
    mask[:, selected] = False
    return mask

def score_standardized(target, prediction):
    (target, prediction) = (np.asarray(target), np.asarray(prediction))
    if target.shape != prediction.shape or not np.isfinite(target).all() or (not np.isfinite(prediction).all()):
        raise ValueError('Targets and predictions must be finite with identical shapes')
    target = np.clip(target, -10.0, 10.0)
    prediction = np.clip(prediction, -10.0, 10.0)
    residual = float(np.sum((target - prediction) ** 2))
    total = float(np.sum(target ** 2))
    return {'r2': 1.0 - residual / total if total > 1e-12 else None, 'rmse': float(np.sqrt(residual / target.size)) if target.size else None, 'n_eval': int(target.size), 'ss_res': residual, 'ss_tot': total}
