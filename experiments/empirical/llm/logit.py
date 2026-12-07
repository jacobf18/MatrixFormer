"""Context-fitted logit kernel ridge with the paper's fixed raw-space task order."""

import numpy as np

from .covariance import estimate_corr


def transform(scores, observed, maximum=None):
    if maximum is None:
        maximum = np.array([scores[observed[:, column], column].max()
                            if observed[:, column].any() else 1. for column in range(scores.shape[1])])
        maximum = np.maximum(maximum, 1e-3)
    proportion = np.clip(scores / maximum, 1e-3, 1 - 1e-3)
    return np.log(proportion / (1 - proportion)) * observed, maximum


def fit(matrix, frozen):
    scores = matrix['B'][frozen['context']].astype(float)
    observed = matrix['O'][frozen['context']].astype(bool)
    values, maximum = transform(scores, observed)
    correlation, mean, scale = estimate_corr(values, observed.astype(float))
    return dict(correlation=correlation, mean=mean, scale=scale, maximum=maximum)


def predict(visible, query, frozen, fitted):
    observed = np.isfinite(visible)
    values, unused = transform(np.where(observed, visible, 0.), observed, fitted['maximum'])
    standardized = np.clip((values - fitted['mean']) / fitted['scale'], -10, 10)
    prediction = np.zeros_like(visible, dtype=float)
    for row, available in enumerate(observed):
        selected = np.flatnonzero(available)
        evaluated = np.flatnonzero(query[row])
        if not selected.size or not evaluated.size:
            continue
        gram = fitted['correlation'][np.ix_(selected, selected)] + .01 * np.eye(selected.size)
        result = fitted['correlation'][np.ix_(evaluated, selected)] @ np.linalg.solve(gram, standardized[row, selected])
        logits = result * fitted['scale'][evaluated] + fitted['mean'][evaluated]
        raw = fitted['maximum'][evaluated] / (1 + np.exp(-logits))
        prediction[row, evaluated] = (raw - frozen['mean'][evaluated]) / frozen['scale'][evaluated]
    return prediction[query]
