from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler


def build_global_expression_pcs(gene_mean: pd.DataFrame, n_pcs: int = 2) -> pd.DataFrame:
    """Extract global expression PCs from aggregated gene means."""
    n_components = min(int(n_pcs), gene_mean.shape[0], gene_mean.shape[1])
    if n_components <= 0:
        return pd.DataFrame(index=gene_mean.index)

    values = StandardScaler().fit_transform(gene_mean.to_numpy(dtype=float))
    pcs = PCA(n_components=n_components, random_state=0).fit_transform(values)
    return pd.DataFrame(
        pcs,
        index=gene_mean.index,
        columns=[f"PC{idx + 1}" for idx in range(n_components)],
    )


def build_confounder_matrix(sample_df: pd.DataFrame, pc_df: pd.DataFrame) -> pd.DataFrame:
    """Build C = [variety, treatment, time, time^2, y_lag1, PC1..PCK]."""
    if sample_df.empty:
        return pd.DataFrame(index=sample_df.index)

    work = sample_df.reset_index(drop=True).copy()
    confounders = pd.DataFrame(index=work.index)
    confounders["variety_H"] = (work["variety"].astype(str) == "H").astype(float)
    confounders["treatment_S"] = (work["treatment"].astype(str) == "S").astype(float)
    time = work["time"].astype(float)
    confounders["time"] = time
    confounders["time2"] = time**2
    confounders["y_lag1"] = work["y_lag1"].astype(float)

    pc_rows = []
    for row in work.itertuples(index=False):
        key = (str(row.environment), int(row.time))
        if key in pc_df.index:
            pc_rows.append(pc_df.loc[key].to_numpy(dtype=float))
        else:
            pc_rows.append(np.zeros(pc_df.shape[1], dtype=float))
    if pc_df.shape[1] > 0:
        pc_values = np.vstack(pc_rows)
        for idx, column in enumerate(pc_df.columns):
            confounders[str(column)] = pc_values[:, idx]

    return confounders.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _fit_predict_ridge(
    C_train: np.ndarray,
    values_train: np.ndarray,
    C_test: np.ndarray,
    weights_train: np.ndarray | None,
) -> np.ndarray:
    if C_train.shape[0] < 3 or np.nanstd(values_train, ddof=1) == 0:
        return np.full(C_test.shape[0], float(np.nanmean(values_train)))
    model = RidgeCV(alphas=np.logspace(-4, 4, 17), fit_intercept=True)
    try:
        model.fit(C_train, values_train, sample_weight=weights_train)
    except TypeError:
        model.fit(C_train, values_train)
    return np.asarray(model.predict(C_test), dtype=float)


def residualize_crossfit(
    y: np.ndarray,
    x: np.ndarray,
    C: pd.DataFrame | np.ndarray,
    env: np.ndarray,
    weights: np.ndarray | None = None,
    model_type: str = "ridge",
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit residuals using leave-one-environment-out folds."""
    if str(model_type).lower() != "ridge":
        raise ValueError("Only ridge residualization is currently supported.")

    y_arr = np.asarray(y, dtype=float).reshape(-1)
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    C_arr = np.asarray(C, dtype=float)
    env_arr = np.asarray(env, dtype=str).reshape(-1)
    w_arr = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)

    if y_arr.shape[0] != x_arr.shape[0] or y_arr.shape[0] != C_arr.shape[0]:
        raise ValueError("y, x, and C must have the same number of rows.")
    if y_arr.shape[0] < 4:
        return y_arr - np.nanmean(y_arr), x_arr - np.nanmean(x_arr)

    y_hat = np.zeros_like(y_arr, dtype=float)
    x_hat = np.zeros_like(x_arr, dtype=float)
    unique_envs = np.unique(env_arr)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for environment in unique_envs:
        test_mask = env_arr == environment
        train_mask = ~test_mask
        if train_mask.sum() >= 3 and test_mask.sum() > 0:
            folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    if len(folds) < 2:
        n_splits = min(4, max(2, y_arr.shape[0] // 3))
        folds = [(train_idx, test_idx) for train_idx, test_idx in KFold(n_splits=n_splits).split(C_arr)]

    for train_idx, test_idx in folds:
        fold_weights = None if w_arr is None else w_arr[train_idx]
        y_hat[test_idx] = _fit_predict_ridge(C_arr[train_idx], y_arr[train_idx], C_arr[test_idx], fold_weights)
        x_hat[test_idx] = _fit_predict_ridge(C_arr[train_idx], x_arr[train_idx], C_arr[test_idx], fold_weights)

    return y_arr - y_hat, x_arr - x_hat


def residualize_matrix_crossfit(
    y: np.ndarray,
    X: np.ndarray,
    C: pd.DataFrame | np.ndarray,
    env: np.ndarray,
    weights: np.ndarray | None = None,
    model_type: str = "ridge",
) -> tuple[np.ndarray, np.ndarray]:
    """Cross-fit residuals for one target and many candidate genes at once."""
    if str(model_type).lower() != "ridge":
        raise ValueError("Only ridge residualization is currently supported.")

    y_arr = np.asarray(y, dtype=float).reshape(-1)
    X_arr = np.asarray(X, dtype=float)
    C_arr = np.asarray(C, dtype=float)
    env_arr = np.asarray(env, dtype=str).reshape(-1)
    w_arr = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)

    if X_arr.ndim != 2:
        raise ValueError("X must be a 2D matrix.")
    if y_arr.shape[0] != X_arr.shape[0] or y_arr.shape[0] != C_arr.shape[0]:
        raise ValueError("y, X, and C must have the same number of rows.")
    if y_arr.shape[0] < 4:
        return y_arr - np.nanmean(y_arr), X_arr - np.nanmean(X_arr, axis=0, keepdims=True)

    y_hat = np.zeros_like(y_arr, dtype=float)
    X_hat = np.zeros_like(X_arr, dtype=float)
    unique_envs = np.unique(env_arr)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for environment in unique_envs:
        test_mask = env_arr == environment
        train_mask = ~test_mask
        if train_mask.sum() >= 3 and test_mask.sum() > 0:
            folds.append((np.where(train_mask)[0], np.where(test_mask)[0]))

    if len(folds) < 2:
        n_splits = min(4, max(2, y_arr.shape[0] // 3))
        folds = [(train_idx, test_idx) for train_idx, test_idx in KFold(n_splits=n_splits).split(C_arr)]

    for train_idx, test_idx in folds:
        fold_weights = None if w_arr is None else w_arr[train_idx]
        y_hat[test_idx] = _fit_predict_ridge(C_arr[train_idx], y_arr[train_idx], C_arr[test_idx], fold_weights)

        if C_arr[train_idx].shape[0] < 3:
            X_hat[test_idx] = np.nanmean(X_arr[train_idx], axis=0, keepdims=True)
            continue
        model = RidgeCV(alphas=np.logspace(-4, 4, 17), fit_intercept=True)
        try:
            model.fit(C_arr[train_idx], X_arr[train_idx], sample_weight=fold_weights)
        except TypeError:
            model.fit(C_arr[train_idx], X_arr[train_idx])
        X_hat[test_idx] = np.asarray(model.predict(C_arr[test_idx]), dtype=float)

    return y_arr - y_hat, X_arr - X_hat


def estimate_theta(
    x_tilde: np.ndarray,
    y_tilde: np.ndarray,
    weights: np.ndarray | None = None,
    ridge_lambda: float = 1e-6,
) -> float:
    """Estimate theta = sum(w*x*y)/(sum(w*x*x)+lambda)."""
    x_arr = np.asarray(x_tilde, dtype=float).reshape(-1)
    y_arr = np.asarray(y_tilde, dtype=float).reshape(-1)
    w_arr = np.ones_like(x_arr, dtype=float) if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.isfinite(w_arr) & (w_arr > 0)
    if not np.any(valid):
        return 0.0
    numerator = float(np.sum(w_arr[valid] * x_arr[valid] * y_arr[valid]))
    denominator = float(np.sum(w_arr[valid] * x_arr[valid] * x_arr[valid]) + float(ridge_lambda))
    if denominator <= 0:
        return 0.0
    return numerator / denominator


def estimate_edge_effect(
    lagged_df: pd.DataFrame,
    confounder_df: pd.DataFrame,
    model_type: str = "ridge",
    ridge_lambda: float = 1e-6,
) -> dict[str, object]:
    """Estimate orthogonalized edge effects globally and by environment."""
    if lagged_df.empty:
        return {"theta_all": 0.0, "theta_by_env": {}, "sign": "positive"}

    weights = lagged_df["weight"].to_numpy(dtype=float)
    y_tilde, x_tilde = residualize_crossfit(
        lagged_df["y_delta"].to_numpy(dtype=float),
        lagged_df["x_lag"].to_numpy(dtype=float),
        confounder_df,
        lagged_df["environment"].to_numpy(dtype=str),
        weights=weights,
        model_type=model_type,
    )
    theta_all = estimate_theta(x_tilde, y_tilde, weights=weights, ridge_lambda=ridge_lambda)

    theta_by_env: dict[str, float] = {}
    env_values = lagged_df["environment"].astype(str).to_numpy()
    for environment in ["HS", "HC", "JS", "JC"]:
        mask = env_values == environment
        theta_by_env[environment] = (
            estimate_theta(x_tilde[mask], y_tilde[mask], weights=weights[mask], ridge_lambda=ridge_lambda)
            if np.any(mask)
            else 0.0
        )

    return {
        "theta_all": float(theta_all),
        "theta_by_env": theta_by_env,
        "sign": "positive" if theta_all >= 0 else "negative",
        "x_tilde": x_tilde,
        "y_tilde": y_tilde,
    }


__all__ = [
    "build_confounder_matrix",
    "build_global_expression_pcs",
    "estimate_edge_effect",
    "estimate_theta",
    "residualize_matrix_crossfit",
    "residualize_crossfit",
]
