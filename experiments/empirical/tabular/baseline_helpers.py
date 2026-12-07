"""Observed-only scaling and memory-bounded baseline adapters from the campaign."""
from types import MethodType
import warnings
import numpy as np
import pandas as pd

def observed_standardize(missing):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center = np.nanmean(missing, axis=0)
        scale = np.nanstd(missing, axis=0)
    center = np.where(np.isfinite(center), center, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 1e-12), scale, 1.0)
    return ((missing - center) / scale, center, scale)

def mice_forest(matrix, seed):
    import miceforest
    frame = pd.DataFrame(matrix, columns=[str(column) for column in range(matrix.shape[1])])
    for parameters in ({}, dict(bagging_fraction=1.0, bagging_freq=0, feature_fraction=0.632)):
        kernel = miceforest.ImputationKernel(frame, num_datasets=5, mean_match_candidates=0, random_state=seed)
        kernel.mice(iterations=5, verbose=False, num_threads=1, **parameters)
        prediction = np.mean([kernel.complete_data(dataset=index).to_numpy() for index in range(5)], axis=0)
        if np.isfinite(prediction).all():
            return prediction
    raise ValueError('Nonfinite MICE-Forest output after the registered no-row-subsampling retry')

def bound_miwae_inference(estimator, rows=256):
    import torch
    if rows < 1:
        raise ValueError('MIWAE inference batch size must be positive')
    original_impute = estimator._miwae_impute
    original_loss = estimator._miwae_loss

    def bounded_impute(instance, iota_x, mask, L):
        with torch.no_grad():
            return torch.cat([original_impute(iota_x[start:start + rows], mask[start:start + rows], L) for start in range(0, len(iota_x), rows)], dim=0)

    def bounded_loss(instance, iota_x, mask):
        if len(iota_x) <= 2 * instance.batch_size:
            return original_loss(iota_x, mask)
        with torch.no_grad():
            return sum((original_loss(iota_x[start:start + rows], mask[start:start + rows]) * len(iota_x[start:start + rows]) / len(iota_x) for start in range(0, len(iota_x), rows)))
    estimator._miwae_impute = MethodType(bounded_impute, estimator)
    estimator._miwae_loss = MethodType(bounded_loss, estimator)
    return estimator
