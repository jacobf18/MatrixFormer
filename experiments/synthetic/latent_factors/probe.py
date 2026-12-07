"""Original eight-fold RidgeCV readout; feature scaling is transductive, target fitting is out-of-fold."""
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
ALPHAS = np.logspace(-3, 5, 17)

def readout_r2(features, targets, n_splits=8, seed=0, return_predictions=False):
    """Original out-of-fold readout, optionally retaining predictions for the filmstrip."""
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    scale = features.std(0)
    keep = scale > 1e-10
    if keep.sum() == 0:
        scores = (float('nan'), float('nan'))
        prediction = np.broadcast_to(targets.mean(0), targets.shape).copy()
    else:
        features = (features[:, keep] - features[:, keep].mean(0)) / scale[keep]
        prediction = np.zeros_like(targets)
        folds = KFold(n_splits=min(n_splits, len(features)), shuffle=True, random_state=seed)
        for train, test in folds.split(features):
            prediction[test] = RidgeCV(alphas=ALPHAS).fit(features[train], targets[train]).predict(features[test])
        r2 = 1 - ((targets - prediction) ** 2).sum(0) / ((targets - targets.mean(0)) ** 2).sum(0)
        scores = (float(r2.mean()), float(r2.min()))
    return (*scores, prediction) if return_predictions else scores
