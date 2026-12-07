"""Original columnwise paper scorer (including its constant-column convention)."""
import numpy as np

def score_predictions(true, prediction, missing, suite):
    if true.shape != prediction.shape or true.shape != missing.shape:
        raise ValueError('Mismatched prediction/data shapes')
    if not np.isfinite(true).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite ground truth or predictions')
    mask = np.isnan(missing)
    if not mask.any():
        raise ValueError('No held-out cells')
    (nrmse, correlations, conventional) = ([], [], [])
    nrmse_skipped = 0
    threshold = 0.001 if suite == 'missbench' else 0.0001
    for column in range(true.shape[1]):
        selected = mask[:, column]
        if not selected.any():
            continue
        truth = true[selected, column]
        predicted = prediction[selected, column]
        error = predicted - truth
        rmse = np.sqrt(np.mean(error ** 2))
        scale = np.std(truth)
        if scale < threshold:
            if rmse < threshold:
                nrmse.append(0.0)
            else:
                nrmse_skipped += 1
        else:
            nrmse.append(float(rmse / scale))
        if selected.sum() < 2:
            continue
        if np.isclose(scale, 0, atol=0.001) or np.isclose(np.std(predicted), 0, atol=0.001):
            correlations.append(0.0)
        else:
            correlation = np.corrcoef(predicted, truth)[0, 1] ** 2
            correlations.append(float(correlation) if np.isfinite(correlation) else 0.0)
        truth64 = truth.astype(np.float64)
        squared_error = float(np.sum((predicted.astype(np.float64) - truth64) ** 2))
        denominator = float(np.sum((truth64 - truth64.mean()) ** 2))
        conventional.append(1.0 - squared_error / denominator if denominator > 0 else float(squared_error == 0))
    error = prediction[mask].astype(np.float64) - true[mask].astype(np.float64)
    observed_scale = np.nanstd(missing.astype(np.float64), axis=0)
    observed_scale = np.where(np.isfinite(observed_scale) & (observed_scale > 1e-12), observed_scale, 1.0)
    standardized_error = ((prediction - true) / observed_scale)[mask]
    return {'nrmse_original': float(np.mean(nrmse)) if nrmse else 0.0, 'corr2_original': float(np.mean(correlations)) if correlations else 0.0 if suite == 'missbench' else None, 'r2_columnwise': float(np.mean(conventional)) if conventional else None, 'rmse': float(np.sqrt(np.mean(error ** 2))), 'mae': float(np.mean(np.abs(error))), 'rmse_observed_standardized': float(np.sqrt(np.mean(standardized_error ** 2))), 'missing_cells': int(mask.sum()), 'nrmse_scored_columns': len(nrmse), 'nrmse_skipped_constant_columns': nrmse_skipped, 'r2_scored_columns': len(conventional)}
