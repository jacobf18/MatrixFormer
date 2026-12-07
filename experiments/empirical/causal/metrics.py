"""Original placebo estimands."""
import numpy as np

def compute_metrics(true: np.ndarray, completed: np.ndarray, treatment_mask: np.ndarray) -> dict[str, float]:
    treated = treatment_mask.astype(bool)
    observed = ~treated
    treated_true = true[treated]
    treated_pred = completed[treated]
    treated_block_rmse = float(np.sqrt(np.mean((treated_true - treated_pred) ** 2)))
    treated_block_mae = float(np.mean(np.abs(treated_true - treated_pred)))
    tau_hat = float(np.mean(treated_true) - np.mean(treated_pred))
    observed_rmse = float(np.sqrt(np.mean((true[observed] - completed[observed]) ** 2)))
    return {'treated_block_rmse': treated_block_rmse, 'treated_block_mae': treated_block_mae, 'tau_hat': tau_hat, 'tau_sq_error': float(tau_hat ** 2), 'tau_abs_error': float(abs(tau_hat)), 'observed_block_rmse': observed_rmse, 'n_treated_cells': int(treated.sum())}
