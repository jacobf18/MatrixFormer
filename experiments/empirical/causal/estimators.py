"""Original SDID/SC/DiD reconstruction, including staggered-panel convention."""
import numpy as np
import pandas as pd

def infer_treated_geometry(treatment_mask: np.ndarray) -> tuple[np.ndarray, int]:
    treated_rows = np.flatnonzero(treatment_mask.any(axis=1))
    if treated_rows.size == 0:
        raise ValueError('No treated cells in treatment_mask.')
    post_cols = np.flatnonzero(treatment_mask.any(axis=0))
    T0 = int(post_cols.min())
    return (treated_rows, T0)

def long_format(y: np.ndarray, treatment_mask: np.ndarray, treated_rows: np.ndarray, T0: int) -> pd.DataFrame:
    (N, T) = y.shape
    treated_unit = np.zeros(N, dtype=bool)
    treated_unit[treated_rows] = True
    tyear = np.where(treated_unit, T0 + 1, 0)
    rows = []
    for i in range(N):
        for t in range(T):
            rows.append({'unit': i + 1, 'time': t + 1, 'outcome': float(y[i, t]), 'treated': int(treated_unit[i]), 'tyear': int(tyear[i]), 'treatment': int(treatment_mask[i, t])})
    return pd.DataFrame(rows)

def run_estimator(df: pd.DataFrame, kwargs: dict):
    from synthdid.synthdid import Synthdid
    model = Synthdid(df, unit='unit', time='time', treatment='treatment', outcome='outcome')
    model.fit(**kwargs)
    omega = np.asarray(model.weights['omega'][0], dtype=np.float64)
    lam = np.asarray(model.weights['lambda'][0], dtype=np.float64)
    return (float(model.att), omega, lam)

def reconstruct_counterfactual(observed: np.ndarray, treatment_mask: np.ndarray, treated_rows: np.ndarray, T0: int, omega: np.ndarray, lam: np.ndarray) -> np.ndarray:
    N = observed.shape[0]
    ctrl_mask = np.ones(N, dtype=bool)
    ctrl_mask[treated_rows] = False
    ctrl_idx = np.flatnonzero(ctrl_mask)
    Y = observed.copy()
    Y[treatment_mask.astype(bool)] = 0.0
    Y_ctrl_post = Y[ctrl_idx][:, T0:]
    Y_ctrl_pre = Y[ctrl_idx][:, :T0]
    sc_path_post = omega @ Y_ctrl_post
    double_avg = omega @ Y_ctrl_pre @ lam
    completed = observed.astype(np.float64).copy()
    for i in treated_rows:
        trt_pre_i = Y[i, :T0]
        lambda_avg_i = trt_pre_i @ lam
        completed[i, T0:] = sc_path_post + (lambda_avg_i - double_avg)
    return completed.astype(np.float32)
