from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Iterable

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.linear_model import RidgeCV
from sklearn.metrics import average_precision_score

from . import causal
from .temporal import aggregate_replicates_with_variance
from .utils import get_logger

logger = get_logger()

if TYPE_CHECKING:
    import anndata as ad


ENV_ORDER = ("HS", "HC", "JS", "JC")
FAITH_PRESCREEN_TOP_GENES = 850
FACTOR_CONTRASTS = {
    "variety": {"HS": 1.0, "HC": 1.0, "JS": -1.0, "JC": -1.0},
    "treatment": {"HS": 1.0, "HC": -1.0, "JS": 1.0, "JC": -1.0},
    "interaction": {"HS": 1.0, "HC": -1.0, "JS": -1.0, "JC": 1.0},
}


@dataclass
class FaithTask:
    metabolite: str
    sample_df: pd.DataFrame
    y: np.ndarray
    x: np.ndarray
    weights: np.ndarray
    env: np.ndarray
    times: np.ndarray


@dataclass
class FitResult:
    beta: np.ndarray
    objective: float
    n_iter: int
    selected_genes: np.ndarray
    selected_gene_metabolites: np.ndarray
    selected_lags: np.ndarray


def load_known_genes(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    gene_path = Path(path)
    if not gene_path.exists():
        raise FileNotFoundError(f"Known salt gene file not found: {gene_path}")
    genes = set()
    for line in gene_path.read_text(encoding="utf-8-sig").splitlines():
        clean = line.strip()
        if clean and not clean.startswith("#"):
            genes.add(clean)
    return genes


def _metabolomics_df(adata: ad.AnnData) -> pd.DataFrame:
    metabolite_names = [str(name) for name in adata.uns["metabolite_names"]]
    metab = adata.obsm.get("metabolomics_scaled", adata.obsm["metabolomics"])
    if isinstance(metab, pd.DataFrame):
        result = metab.copy(deep=False)
    else:
        result = pd.DataFrame(np.asarray(metab, dtype=np.float32), index=adata.obs_names, columns=metabolite_names)
    result.index = adata.obs_names.astype(str)
    result.columns = metabolite_names
    return result


def _build_faith_confounder_matrix(sample_df: pd.DataFrame, pc_df: pd.DataFrame) -> pd.DataFrame:
    work = sample_df.reset_index(drop=True).copy()
    confounders = pd.DataFrame(index=work.index)
    time = work["time"].astype(float)
    confounders["time"] = time
    confounders["time2"] = time**2
    confounders["y_lag1"] = work["y_lag1"].astype(float)

    if pc_df.shape[1] > 0:
        pc_rows = []
        for row in work.itertuples(index=False):
            key = (str(row.environment), int(row.time))
            if key in pc_df.index:
                pc_rows.append(pc_df.loc[key].to_numpy(dtype=float))
            else:
                pc_rows.append(np.zeros(pc_df.shape[1], dtype=float))
        pc_values = np.vstack(pc_rows)
        for idx, column in enumerate(pc_df.columns):
            confounders[str(column)] = pc_values[:, idx]
    return confounders.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _ordinal_rank_desc(series: pd.Series) -> pd.Series:
    work = pd.DataFrame({"Score": series.astype(float)})
    work["_Gene"] = work.index.astype(str)
    ordered = work.sort_values(["Score", "_Gene"], ascending=[False, True], kind="mergesort").index
    ranks = pd.Series(np.arange(1, len(ordered) + 1, dtype=int), index=ordered)
    return ranks.reindex(series.index).astype(int)


def _pearson_abs_corr_matrix(genes: np.ndarray, metabolites: np.ndarray) -> np.ndarray:
    genes_centered = genes - genes.mean(axis=0, keepdims=True)
    metabolites_centered = metabolites - metabolites.mean(axis=0, keepdims=True)
    gene_norm = np.sqrt(np.sum(genes_centered * genes_centered, axis=0))
    metab_norm = np.sqrt(np.sum(metabolites_centered * metabolites_centered, axis=0))
    denom = gene_norm[:, None] * metab_norm[None, :]
    corr = np.zeros((genes.shape[1], metabolites.shape[1]), dtype=np.float64)
    valid = np.isfinite(denom) & (denom > 0)
    numerator = genes_centered.T @ metabolites_centered
    corr[valid] = numerator[valid] / denom[valid]
    return np.abs(np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0))


def _topk_mean_by_row(values: np.ndarray, k: int = 3) -> np.ndarray:
    if values.size == 0 or values.shape[1] == 0:
        return np.zeros(values.shape[0], dtype=np.float64)
    top_k = min(int(k), values.shape[1])
    top_values = np.partition(values, -top_k, axis=1)[:, -top_k:]
    return top_values.mean(axis=1)


def _lagged_gene_metabolite_state_frames(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    lag: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if lag < 0:
        raise ValueError("FAITH-Net prescreen MAS supports non-negative lag values.")

    if lag == 0:
        common_index = gene_mean.index.intersection(metab_mean.index)
        return gene_mean.loc[common_index], metab_mean.loc[common_index]

    gene_rows = []
    metab_rows = []
    for environment, time in metab_mean.index:
        gene_key = (str(environment), int(time) - lag)
        metab_key = (environment, time)
        if gene_key in gene_mean.index:
            gene_rows.append(gene_mean.loc[gene_key])
            metab_rows.append(metab_mean.loc[metab_key])
    if not gene_rows:
        return (
            pd.DataFrame(columns=gene_mean.columns, dtype=float),
            pd.DataFrame(columns=metab_mean.columns, dtype=float),
        )
    return pd.DataFrame(gene_rows), pd.DataFrame(metab_rows)


def _lagged_top3_pearson_mas(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    lags: tuple[int, ...] = (0, 1, 2),
) -> pd.Series:
    """Mean of the top three absolute gene-metabolite Pearson correlations over lags."""
    lag_corrs = []
    for lag in lags:
        gene_lagged, metab_lagged = _lagged_gene_metabolite_state_frames(gene_mean, metab_mean, lag)
        genes = gene_lagged.to_numpy(dtype=np.float64)
        metabolites = metab_lagged.to_numpy(dtype=np.float64)
        if genes.shape[0] < 3 or genes.shape[1] == 0 or metabolites.shape[1] == 0:
            continue
        lag_corrs.append(_pearson_abs_corr_matrix(genes, metabolites))

    if not lag_corrs:
        return pd.Series(0.0, index=gene_mean.columns.astype(str), dtype=float)
    all_corrs = np.concatenate(lag_corrs, axis=1)
    mas = _topk_mean_by_row(all_corrs, k=3)
    return pd.Series(mas, index=gene_mean.columns.astype(str), dtype=float)


def _salt_response_top3_strength(
    gene_mean: pd.DataFrame,
) -> pd.Series:
    contrast_blocks = []
    for salt_environment, control_environment in (("HS", "HC"), ("JS", "JC")):
        if (
            salt_environment not in gene_mean.index.get_level_values("environment")
            or control_environment not in gene_mean.index.get_level_values("environment")
        ):
            continue
        salt = gene_mean.xs(salt_environment, level="environment").sort_index()
        control = gene_mean.xs(control_environment, level="environment").sort_index()
        common_times = salt.index.intersection(control.index)
        if len(common_times) == 0:
            continue
        contrast_blocks.append(
            np.abs(
                salt.loc[common_times].to_numpy(dtype=np.float64)
                - control.loc[common_times].to_numpy(dtype=np.float64)
            )
        )

    if not contrast_blocks:
        return pd.Series(0.0, index=gene_mean.columns.astype(str), dtype=float)
    contrasts = np.vstack(contrast_blocks)
    top_k = min(3, contrasts.shape[0])
    strength = np.partition(contrasts, -top_k, axis=0)[-top_k:, :].mean(axis=0)
    return pd.Series(strength, index=gene_mean.columns.astype(str), dtype=float)


def _global_salt_mas_prescreen(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    *,
    top_k: int = FAITH_PRESCREEN_TOP_GENES,
) -> tuple[list[str], pd.DataFrame]:
    """Global high-recall prescreen from salt-response and lagged MAS min-rank union."""
    s_salt = _salt_response_top3_strength(gene_mean)
    mas = _lagged_top3_pearson_mas(gene_mean, metab_mean)

    rank_s_salt = _ordinal_rank_desc(s_salt)
    rank_mas = _ordinal_rank_desc(mas)
    rank_best = pd.concat(
        [rank_s_salt.rename("Rank_S_salt"), rank_mas.rename("Rank_MAS")],
        axis=1,
    ).min(axis=1)

    table = pd.DataFrame(
        {
            "Gene": s_salt.index.astype(str),
            "S_salt": s_salt.astype(float).to_numpy(),
            "MAS": mas.reindex(s_salt.index).astype(float).fillna(0.0).to_numpy(),
            "Rank_S_salt": rank_s_salt.reindex(s_salt.index).astype(int).to_numpy(),
            "Rank_MAS": rank_mas.reindex(s_salt.index).astype(int).to_numpy(),
            "Rank_best": rank_best.reindex(s_salt.index).astype(int).to_numpy(),
        }
    )
    table["PrescreenScore"] = 1.0 / table["Rank_best"].astype(float)
    table = table.sort_values(["Rank_best", "Gene"], ascending=[True, True], kind="mergesort").reset_index(drop=True)
    selected = table.head(max(1, int(top_k)))["Gene"].astype(str).tolist()
    table["SelectedGlobalPrescreen"] = table["Gene"].astype(str).isin(selected).astype(int)
    return selected, table


def _build_lagged_design(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_weight: pd.DataFrame,
    metabolite: str,
    genes: list[str],
    max_lag: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, object]] = []
    x_rows: list[np.ndarray] = []
    max_lag = int(max_lag)
    for environment in ENV_ORDER:
        if environment not in metab_mean.index.get_level_values("environment"):
            continue
        metab_env = metab_mean.xs(environment, level="environment").sort_index()
        for time in metab_env.index.astype(int).tolist():
            y_key = (environment, int(time))
            y_lag_key = (environment, int(time) - 1)
            lag_keys = [(environment, int(time) - lag) for lag in range(0, max_lag + 1)]
            if y_lag_key not in metab_mean.index or any(key not in gene_mean.index for key in lag_keys):
                continue
            lag_blocks = [gene_mean.loc[key, genes].to_numpy(dtype=np.float32) for key in lag_keys]
            rows.append(
                {
                    "environment": environment,
                    "variety": environment[0],
                    "treatment": environment[1],
                    "time": int(time),
                    "metabolite": str(metabolite),
                    "y_level": float(metab_mean.loc[y_key, metabolite]),
                    "y_lag1": float(metab_mean.loc[y_lag_key, metabolite]),
                    "weight": float(metab_weight.loc[y_key, metabolite]) if y_key in metab_weight.index else 1.0,
                }
            )
            x_rows.append(np.concatenate(lag_blocks).astype(np.float32, copy=False))
    if not rows:
        return pd.DataFrame(), np.empty((0, len(genes) * (max_lag + 1)), dtype=np.float32)
    return pd.DataFrame(rows), np.vstack(x_rows).astype(np.float32, copy=False)


def _residualize_and_anchor_task(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_weight: pd.DataFrame,
    pc_df: pd.DataFrame,
    metabolite: str,
    genes: list[str],
    config,
    *,
    gamma_v: float,
    gamma_t: float,
    gamma_vt: float,
    row_mask: np.ndarray | None = None,
) -> FaithTask | None:
    sample_df, x = _build_lagged_design(
        gene_mean,
        metab_mean,
        metab_weight,
        metabolite,
        genes,
        int(config.max_lag),
    )
    if sample_df.empty or x.shape[0] < 6:
        return None
    if row_mask is not None:
        row_mask = np.asarray(row_mask, dtype=bool)
        sample_df = sample_df.loc[row_mask].reset_index(drop=True)
        x = x[row_mask]
        if sample_df.empty or x.shape[0] < 6:
            return None

    confounders = _build_faith_confounder_matrix(sample_df, pc_df)
    weights = sample_df["weight"].to_numpy(dtype=float)
    y_tilde, x_tilde = causal.residualize_matrix_crossfit(
        sample_df["y_level"].to_numpy(dtype=float),
        x,
        confounders,
        sample_df["environment"].to_numpy(dtype=str),
        weights=weights,
        model_type=config.orthogonal_model,
    )
    env = sample_df["environment"].astype(str).to_numpy()
    y_anchor = _factored_anchor_transform(y_tilde, env, gamma_v=gamma_v, gamma_t=gamma_t, gamma_vt=gamma_vt)
    x_anchor = _factored_anchor_transform(x_tilde, env, gamma_v=gamma_v, gamma_t=gamma_t, gamma_vt=gamma_vt)
    return FaithTask(
        metabolite=str(metabolite),
        sample_df=sample_df.reset_index(drop=True),
        y=np.asarray(y_anchor, dtype=np.float32).reshape(-1),
        x=np.asarray(x_anchor, dtype=np.float32),
        weights=np.asarray(weights, dtype=np.float32),
        env=env,
        times=sample_df["time"].to_numpy(dtype=int),
    )


def _contrast_projection(values: np.ndarray, env: np.ndarray, contrast_name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    one_dim = arr.ndim == 1
    if one_dim:
        arr = arr.reshape(-1, 1)
    env_arr = np.asarray(env, dtype=str).reshape(-1)
    contrast = np.asarray([FACTOR_CONTRASTS[contrast_name].get(str(e), 0.0) for e in env_arr], dtype=float)
    denom = float(np.dot(contrast, contrast))
    if denom <= 0:
        proj = np.zeros_like(arr, dtype=float)
    else:
        coef = (contrast.reshape(1, -1) @ arr) / denom
        proj = contrast.reshape(-1, 1) @ coef
    return proj.reshape(-1) if one_dim else proj


def _factored_anchor_transform(
    values: np.ndarray,
    env: np.ndarray,
    *,
    gamma_v: float,
    gamma_t: float,
    gamma_vt: float,
) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    one_dim = arr.ndim == 1
    if one_dim:
        arr = arr.reshape(-1, 1)
    pv = _contrast_projection(arr, env, "variety")
    pt = _contrast_projection(arr, env, "treatment")
    pvt = _contrast_projection(arr, env, "interaction")
    residual = arr - pv - pt - pvt
    transformed = residual + np.sqrt(float(gamma_v)) * pv + np.sqrt(float(gamma_t)) * pt + np.sqrt(float(gamma_vt)) * pvt
    return transformed.reshape(-1) if one_dim else transformed


def _standardize_tasks(tasks: list[FaithTask]) -> list[FaithTask]:
    result = []
    for task in tasks:
        x = np.asarray(task.x, dtype=np.float32)
        y = np.asarray(task.y, dtype=np.float32)
        x_mean = x.mean(axis=0, keepdims=True)
        x_std = x.std(axis=0, ddof=1, keepdims=True)
        x_std = np.where(np.isfinite(x_std) & (x_std > 1e-8), x_std, 1.0)
        y_mean = float(y.mean())
        y_std = float(y.std(ddof=1))
        if not np.isfinite(y_std) or y_std <= 1e-8:
            y_std = 1.0
        result.append(
            FaithTask(
                metabolite=task.metabolite,
                sample_df=task.sample_df,
                y=((y - y_mean) / y_std).astype(np.float32),
                x=((x - x_mean) / x_std).astype(np.float32),
                weights=task.weights.astype(np.float32),
                env=task.env,
                times=task.times,
            )
        )
    return result


def _loss_and_gradient(beta: np.ndarray, tasks: list[FaithTask], n_genes: int, max_lag: int) -> tuple[float, np.ndarray]:
    grad = np.zeros_like(beta, dtype=np.float32)
    loss = 0.0
    for m_idx, task in enumerate(tasks):
        x = np.asarray(task.x, dtype=np.float32)
        y = np.asarray(task.y, dtype=np.float32)
        w = np.asarray(task.weights, dtype=np.float32)
        coef = beta[:, m_idx, :].reshape(-1)
        residual = x @ coef - y
        n = max(1, int(x.shape[0]))
        loss += float(np.sum(w * residual * residual) / n)
        g_flat = (2.0 / n) * (x.T @ (w * residual))
        grad[:, m_idx, :] = g_flat.reshape(n_genes, max_lag)
    return loss, grad


def _penalty(beta: np.ndarray, lambda1: float, lambda2: float, lambda3: float) -> float:
    return (
        float(lambda1) * float(np.sum(np.linalg.norm(beta.reshape(beta.shape[0], -1), axis=1)))
        + float(lambda2) * float(np.sum(np.linalg.norm(beta, axis=2)))
        + float(lambda3) * float(np.sum(np.abs(beta)))
    )


def _prox_tree(beta: np.ndarray, step: float, lambda1: float, lambda2: float, lambda3: float) -> np.ndarray:
    out = np.sign(beta) * np.maximum(np.abs(beta) - step * float(lambda3), 0.0)

    gm_norm = np.linalg.norm(out, axis=2, keepdims=True)
    gm_scale = np.maximum(0.0, 1.0 - (step * float(lambda2)) / np.maximum(gm_norm, 1e-12))
    out = out * gm_scale

    gene_view = out.reshape(out.shape[0], -1)
    gene_norm = np.linalg.norm(gene_view, axis=1, keepdims=True)
    gene_scale = np.maximum(0.0, 1.0 - (step * float(lambda1)) / np.maximum(gene_norm, 1e-12))
    out = (gene_view * gene_scale).reshape(out.shape)
    return out.astype(np.float32, copy=False)


def _estimate_lipschitz(tasks: list[FaithTask]) -> float:
    total = 0.0
    for task in tasks:
        x = np.asarray(task.x, dtype=np.float32)
        if x.size == 0:
            continue
        w_sqrt = np.sqrt(np.asarray(task.weights, dtype=np.float32)).reshape(-1, 1)
        xw = w_sqrt * x
        try:
            spectral = float(np.linalg.norm(xw, ord=2) ** 2)
        except Exception:
            spectral = float(np.linalg.norm(xw, ord="fro") ** 2)
        total += (2.0 / max(1, x.shape[0])) * spectral
    return max(total, 1e-6)


def _selection_masks(beta: np.ndarray, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    selected_gm = np.linalg.norm(beta, axis=2) > eps
    selected_genes = np.linalg.norm(beta.reshape(beta.shape[0], -1), axis=1) > eps
    selected_lags = np.zeros_like(beta, dtype=bool)
    for g_idx, m_idx in zip(*np.where(selected_gm)):
        lag_idx = int(np.argmax(np.abs(beta[g_idx, m_idx, :])))
        selected_lags[g_idx, m_idx, lag_idx] = True
    return selected_genes, selected_gm, selected_lags


def fit_tree_guided_multitask(
    tasks: list[FaithTask],
    n_genes: int,
    n_metabolites: int,
    max_lag: int,
    *,
    lambda1: float,
    rho2: float,
    rho3: float,
    max_iter: int,
    tol: float,
    beta_init: np.ndarray | None = None,
) -> FitResult:
    lambda2 = float(rho2) * float(lambda1)
    lambda3 = float(rho3) * float(lambda1)
    beta = (
        np.zeros((n_genes, n_metabolites, max_lag), dtype=np.float32)
        if beta_init is None
        else np.asarray(beta_init, dtype=np.float32).copy()
    )
    z = beta.copy()
    t_value = 1.0
    lipschitz = _estimate_lipschitz(tasks)
    step = 1.0 / lipschitz
    prev_obj: float | None = None
    objective = np.inf
    n_iter = 0

    for iter_idx in range(1, int(max_iter) + 1):
        smooth_loss, grad = _loss_and_gradient(z, tasks, n_genes, max_lag)
        beta_next = _prox_tree(z - step * grad, step, lambda1, lambda2, lambda3)
        smooth_next, _ = _loss_and_gradient(beta_next, tasks, n_genes, max_lag)
        objective = smooth_next + _penalty(beta_next, lambda1, lambda2, lambda3)
        if prev_obj is not None and abs(prev_obj - objective) <= float(tol) * max(1.0, abs(prev_obj)):
            beta = beta_next
            n_iter = iter_idx
            break
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_value * t_value))
        z = beta_next + ((t_value - 1.0) / t_next) * (beta_next - beta)
        beta = beta_next
        t_value = t_next
        prev_obj = objective
        n_iter = iter_idx

    selected_genes, selected_gm, selected_lags = _selection_masks(beta)
    return FitResult(
        beta=beta,
        objective=float(objective),
        n_iter=int(n_iter),
        selected_genes=selected_genes,
        selected_gene_metabolites=selected_gm,
        selected_lags=selected_lags,
    )


def _gradient_at_zero(tasks: list[FaithTask], n_genes: int, n_metabolites: int, max_lag: int) -> np.ndarray:
    beta0 = np.zeros((n_genes, n_metabolites, max_lag), dtype=np.float32)
    _loss, grad = _loss_and_gradient(beta0, tasks, n_genes, max_lag)
    return grad


def _select_lambda(
    tasks: list[FaithTask],
    n_genes: int,
    n_metabolites: int,
    max_lag: int,
    config,
) -> tuple[float, pd.DataFrame, FitResult]:
    grad0 = _gradient_at_zero(tasks, n_genes, n_metabolites, max_lag)
    lambda_max = float(np.max(np.linalg.norm(grad0.reshape(n_genes, -1), axis=1)))
    if not np.isfinite(lambda_max) or lambda_max <= 0:
        lambda_max = 1.0
    lambda_min = lambda_max * 0.01
    path = np.geomspace(lambda_max, lambda_min, num=int(config.faith_lambda_path_size))
    target_q = int(config.faith_q)
    records = []
    beta_init = None
    best_fit: FitResult | None = None
    best_lambda = float(path[-1])
    best_distance = np.inf
    for value in path:
        fit = fit_tree_guided_multitask(
            tasks,
            n_genes,
            n_metabolites,
            max_lag,
            lambda1=float(value),
            rho2=float(config.faith_rho2),
            rho3=float(config.faith_rho3),
            max_iter=int(config.faith_fista_max_iter),
            tol=float(config.faith_fista_tol),
            beta_init=beta_init,
        )
        beta_init = fit.beta
        selected_count = int(fit.selected_genes.sum())
        distance = abs(selected_count - target_q)
        records.append(
            {
                "Lambda1": float(value),
                "SelectedGenes": selected_count,
                "TargetQ": target_q,
                "Objective": float(fit.objective),
                "Iterations": int(fit.n_iter),
            }
        )
        if distance < best_distance or (distance == best_distance and value > best_lambda):
            best_distance = distance
            best_lambda = float(value)
            best_fit = fit
    if best_fit is None:
        best_fit = fit_tree_guided_multitask(
            tasks,
            n_genes,
            n_metabolites,
            max_lag,
            lambda1=best_lambda,
            rho2=float(config.faith_rho2),
            rho3=float(config.faith_rho3),
            max_iter=int(config.faith_fista_max_iter),
            tol=float(config.faith_fista_tol),
        )
    return best_lambda, pd.DataFrame.from_records(records), best_fit


def _subset_task(task: FaithTask, mask: np.ndarray) -> FaithTask | None:
    mask = np.asarray(mask, dtype=bool)
    if mask.sum() < 4:
        return None
    return FaithTask(
        metabolite=task.metabolite,
        sample_df=task.sample_df.loc[mask].reset_index(drop=True),
        y=task.y[mask],
        x=task.x[mask],
        weights=task.weights[mask],
        env=task.env[mask],
        times=task.times[mask],
    )


def _make_cpss_splits(tasks: list[FaithTask], *, B: int, random_state: int) -> list[tuple[list[np.ndarray], list[np.ndarray]]]:
    rng = np.random.default_rng(int(random_state))
    splits = []
    for _ in range(int(B)):
        half_masks: list[np.ndarray] = []
        comp_masks: list[np.ndarray] = []
        for task in tasks:
            half = np.zeros(len(task.y), dtype=bool)
            for environment in np.unique(task.env):
                env_idx = np.where(task.env == environment)[0]
                env_times = np.unique(task.times[env_idx])
                rng.shuffle(env_times)
                n_half = max(1, len(env_times) // 2)
                selected_times = set(int(t) for t in env_times[:n_half])
                half[env_idx] = np.asarray([int(t) in selected_times for t in task.times[env_idx]], dtype=bool)
            comp = ~half
            half_masks.append(half)
            comp_masks.append(comp)
        splits.append((half_masks, comp_masks))
    return splits


def _run_cpss(
    tasks: list[FaithTask],
    n_genes: int,
    n_metabolites: int,
    max_lag: int,
    lambda1: float,
    config,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    gene_counts = np.zeros(n_genes, dtype=float)
    gm_counts = np.zeros((n_genes, n_metabolites), dtype=float)
    lag_counts = np.zeros((n_genes, n_metabolites, max_lag), dtype=float)
    q_values: list[int] = []
    denom = 0
    splits = _make_cpss_splits(tasks, B=int(config.bootstrap), random_state=int(config.random_state))
    for split_idx, (half_masks, comp_masks) in enumerate(splits):
        for masks in (half_masks, comp_masks):
            sub_tasks = []
            for task, mask in zip(tasks, masks):
                sub_task = _subset_task(task, mask)
                if sub_task is not None:
                    sub_tasks.append(sub_task)
            if len(sub_tasks) != len(tasks):
                continue
            fit = fit_tree_guided_multitask(
                sub_tasks,
                n_genes,
                n_metabolites,
                max_lag,
                lambda1=lambda1,
                rho2=float(config.faith_rho2),
                rho3=float(config.faith_rho3),
                max_iter=int(config.faith_fista_max_iter),
                tol=float(config.faith_fista_tol),
            )
            gene_counts += fit.selected_genes.astype(float)
            gm_counts += fit.selected_gene_metabolites.astype(float)
            lag_counts += fit.selected_lags.astype(float)
            q_values.append(int(fit.selected_genes.sum()))
            denom += 1
        if (split_idx + 1) % 10 == 0:
            logger.info("FAITH-Net CPSS completed %d/%d complementary splits.", split_idx + 1, len(splits))
    denom = max(1, denom)
    q_mean = float(np.mean(q_values)) if q_values else 0.0
    return gene_counts / denom, gm_counts / denom, lag_counts / denom, q_mean


def _fit_ridge_for_tasks(tasks: list[FaithTask], train_masks: list[np.ndarray]) -> list[np.ndarray]:
    coefs = []
    for task, train_mask in zip(tasks, train_masks):
        train_mask = np.asarray(train_mask, dtype=bool)
        if train_mask.sum() < 3:
            coefs.append(np.zeros(task.x.shape[1], dtype=float))
            continue
        model = RidgeCV(alphas=np.logspace(-4, 4, 17), fit_intercept=True)
        try:
            model.fit(task.x[train_mask], task.y[train_mask], sample_weight=task.weights[train_mask])
        except TypeError:
            model.fit(task.x[train_mask], task.y[train_mask])
        coefs.append(np.asarray(model.coef_, dtype=float).reshape(-1))
    return coefs


def _invariance_deviation_for_gamma(tasks: list[FaithTask]) -> tuple[float, float]:
    deviations = []
    for variety in ("H", "J"):
        train_masks = [np.asarray([not str(env).startswith(variety) for env in task.env], dtype=bool) for task in tasks]
        test_masks = [~mask for mask in train_masks]
        coefs = _fit_ridge_for_tasks(tasks, train_masks)
        residual_parts = []
        env_parts = []
        for task, coef, test_mask in zip(tasks, coefs, test_masks):
            if test_mask.sum() < 2:
                continue
            residual = task.y[test_mask] - task.x[test_mask] @ coef
            residual_parts.append(residual)
            env_parts.extend(task.env[test_mask].tolist())
        if not residual_parts:
            continue
        residual_all = np.concatenate(residual_parts)
        env_all = np.asarray(env_parts, dtype=str)
        pv = _contrast_projection(residual_all, env_all, "variety")
        denom = float(np.sum(residual_all * residual_all)) + 1e-8
        deviations.append(float(np.sum(pv * pv) / denom))
    if not deviations:
        return 0.0, 0.0
    values = np.asarray(deviations, dtype=float)
    se = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
    return float(values.mean()), se


def _joint_invariance_deviation_for_gamma(tasks: list[FaithTask], config) -> tuple[float, float]:
    deviations = []
    lag_count = int(config.max_lag) + 1
    n_genes = int(tasks[0].x.shape[1] // lag_count) if tasks else 0
    n_metabolites = len(tasks)
    max_lag = lag_count
    if n_genes <= 0 or n_metabolites <= 0:
        return 0.0, 0.0

    for variety in ("H", "J"):
        train_tasks: list[FaithTask] = []
        test_masks: list[np.ndarray] = []
        for task in tasks:
            train_mask = np.asarray([not str(env).startswith(variety) for env in task.env], dtype=bool)
            test_mask = ~train_mask
            train_task = _subset_task(task, train_mask)
            if train_task is None or test_mask.sum() < 2:
                train_tasks = []
                break
            train_tasks.append(train_task)
            test_masks.append(test_mask)
        if len(train_tasks) != len(tasks):
            continue

        _lambda1, _lambda_path, fit = _select_lambda(train_tasks, n_genes, n_metabolites, max_lag, config)
        residual_parts = []
        env_parts = []
        for m_idx, (task, test_mask) in enumerate(zip(tasks, test_masks)):
            coef = fit.beta[:, m_idx, :].reshape(-1)
            residual = task.y[test_mask] - task.x[test_mask] @ coef
            residual_parts.append(residual)
            env_parts.extend(task.env[test_mask].tolist())
        if not residual_parts:
            continue
        residual_all = np.concatenate(residual_parts)
        env_all = np.asarray(env_parts, dtype=str)
        pv = _contrast_projection(residual_all, env_all, "variety")
        denom = float(np.sum(residual_all * residual_all)) + 1e-8
        deviations.append(float(np.sum(pv * pv) / denom))

    if not deviations:
        return 0.0, 0.0
    values = np.asarray(deviations, dtype=float)
    se = float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0
    return float(values.mean()), se


def _select_gamma(
    base_inputs: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame],
    metabolites: list[str],
    genes: list[str],
    config,
) -> tuple[float, float, pd.DataFrame]:
    gene_mean, metab_mean, metab_weight, pc_df = base_inputs
    gamma_records = []
    proxy_scores = []
    for gamma in config.faith_gamma_v_grid:
        tasks = []
        for metabolite in metabolites:
            task = _residualize_and_anchor_task(
                gene_mean,
                metab_mean,
                metab_weight,
                pc_df,
                metabolite,
                genes,
                config,
                gamma_v=float(gamma),
                gamma_t=float(config.faith_gamma_t),
                gamma_vt=float(gamma),
            )
            if task is not None:
                tasks.append(task)
        tasks = _standardize_tasks(tasks)
        score, se = _invariance_deviation_for_gamma(tasks)
        proxy_scores.append((float(gamma), score, se))
        gamma_records.append(
            {
                "GammaV": float(gamma),
                "GammaT": float(config.faith_gamma_t),
                "GammaVT": float(gamma),
                "Stage": "proxy",
                "InvarianceDeviation": float(score),
                "SE": float(se),
                "SelectedForReducedGrid": 0,
                "InOneSERegion": 0,
                "MainGamma": 0,
            }
        )

    proxy_scores_sorted = sorted(proxy_scores, key=lambda item: (item[1], item[0]))
    reduced = sorted(gamma for gamma, _score, _se in proxy_scores_sorted[: min(3, len(proxy_scores_sorted))])
    for record in gamma_records:
        if float(record["GammaV"]) in reduced:
            record["SelectedForReducedGrid"] = 1

    full_scores = []
    for gamma in reduced:
        tasks = []
        for metabolite in metabolites:
            task = _residualize_and_anchor_task(
                gene_mean,
                metab_mean,
                metab_weight,
                pc_df,
                metabolite,
                genes,
                config,
                gamma_v=float(gamma),
                gamma_t=float(config.faith_gamma_t),
                gamma_vt=float(gamma),
            )
            if task is not None:
                tasks.append(task)
        tasks = _standardize_tasks(tasks)
        score, se = _joint_invariance_deviation_for_gamma(tasks, config)
        full_scores.append((float(gamma), score, se))
        gamma_records.append(
            {
                "GammaV": float(gamma),
                "GammaT": float(config.faith_gamma_t),
                "GammaVT": float(gamma),
                "Stage": "full_joint_calibration",
                "InvarianceDeviation": float(score),
                "SE": float(se),
                "SelectedForReducedGrid": 1,
                "InOneSERegion": 0,
                "MainGamma": 0,
            }
        )

    if not full_scores:
        return 1.0, 1.0, pd.DataFrame.from_records(gamma_records)

    best_gamma, best_score, best_se = sorted(full_scores, key=lambda item: (item[1], item[0]))[0]
    threshold = float(best_score + best_se)
    region = sorted(gamma for gamma, score, _se in full_scores if score <= threshold)
    gamma_v = float(min(region)) if region else float(best_gamma)
    gamma_vt = gamma_v

    for record in gamma_records:
        if record["Stage"] == "full_joint_calibration" and float(record["GammaV"]) in region:
            record["InOneSERegion"] = 1
        if record["Stage"] == "full_joint_calibration" and float(record["GammaV"]) == gamma_v:
            record["MainGamma"] = 1

    return gamma_v, gamma_vt, pd.DataFrame.from_records(gamma_records)


def _theta_by_environment(task: FaithTask, beta_gml: np.ndarray, gene_idx: int, max_lag: int) -> dict[str, float]:
    best_lag_idx = int(np.argmax(np.abs(beta_gml)))
    col_idx = gene_idx * max_lag + best_lag_idx
    result = {}
    for environment in ENV_ORDER:
        mask = task.env == environment
        if not np.any(mask):
            result[f"Theta_{environment}"] = 0.0
            continue
        result[f"Theta_{environment}"] = _weighted_univariate_theta(
            task.x[mask, col_idx],
            task.y[mask],
            task.weights[mask],
        )
    return result


def _weighted_univariate_theta(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    w_arr = np.asarray(w, dtype=float).reshape(-1)
    denom = float(np.sum(w_arr * x_arr * x_arr)) + 1e-8
    if denom <= 0:
        return 0.0
    return float(np.sum(w_arr * x_arr * y_arr) / denom)


def _build_edge_tables(
    tasks: list[FaithTask],
    genes: list[str],
    known_set: set[str],
    final_fit: FitResult,
    pi_g: np.ndarray,
    pi_gm: np.ndarray,
    lag_freq: np.ndarray,
    prescreen_info: pd.DataFrame,
    config,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    lag_count = int(config.max_lag) + 1
    prescreen_lookup = prescreen_info.set_index("Gene", drop=False) if not prescreen_info.empty else pd.DataFrame()
    for m_idx, task in enumerate(tasks):
        for g_idx, gene in enumerate(genes):
            coef = final_fit.beta[g_idx, m_idx, :]
            best_lag_idx = int(np.argmax(np.abs(coef)))
            theta = float(coef[best_lag_idx])
            edge_pi = float(pi_gm[g_idx, m_idx])
            theta_env = _theta_by_environment(task, coef, g_idx, lag_count)
            info = prescreen_lookup.loc[gene] if gene in prescreen_lookup.index else None
            rows.append(
                {
                    "Gene": gene,
                    "Metabolite": task.metabolite,
                    "Direction": f"{gene}(t-{best_lag_idx}) -> {task.metabolite}(t)",
                    "BestLag": int(best_lag_idx),
                    "Theta": theta,
                    "Sign": "positive" if theta >= 0 else "negative",
                    "Pi_g": float(pi_g[g_idx]),
                    "Pi_gm": edge_pi,
                    "LagFreq_l0": float(lag_freq[g_idx, m_idx, 0]) if lag_count >= 1 else 0.0,
                    "LagFreq_l1": float(lag_freq[g_idx, m_idx, 1]) if lag_count >= 2 else 0.0,
                    "LagFreq_l2": float(lag_freq[g_idx, m_idx, 2]) if lag_count >= 3 else 0.0,
                    "PrescreenScore": float(info["PrescreenScore"]) if info is not None else 0.0,
                    "S_salt": float(info["S_salt"]) if info is not None else 0.0,
                    "MAS": float(info["MAS"]) if info is not None else 0.0,
                    "Rank_S_salt": int(info["Rank_S_salt"]) if info is not None else 0,
                    "Rank_MAS": int(info["Rank_MAS"]) if info is not None else 0,
                    "Rank_best": int(info["Rank_best"]) if info is not None else 0,
                    "KnownSaltGene": int(gene in known_set),
                    "NetworkLevel": "causal_network" if edge_pi >= float(config.faith_pi_thr) else "all_edges",
                    **theta_env,
                }
            )
    all_edges = pd.DataFrame.from_records(rows)
    if not all_edges.empty:
        all_edges = all_edges.sort_values(
            ["Pi_g", "Pi_gm", "Theta", "Gene", "Metabolite"],
            ascending=[False, False, False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)
    causal_network = all_edges.loc[all_edges["Pi_gm"].astype(float) >= float(config.faith_pi_thr)].copy()
    causal_network = causal_network.sort_values(
        ["Pi_gm", "Pi_g", "Theta", "Gene", "Metabolite"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    gene_ranking = _build_gene_ranking(all_edges, causal_network, genes, known_set, pi_g, pi_gm)
    return all_edges, causal_network, gene_ranking


def _build_gene_ranking(
    all_edges: pd.DataFrame,
    causal_network: pd.DataFrame,
    genes: list[str],
    known_set: set[str],
    pi_g: np.ndarray,
    pi_gm: np.ndarray,
) -> pd.DataFrame:
    rows = []
    for g_idx, gene in enumerate(genes):
        max_edge = float(np.max(pi_gm[g_idx, :])) if pi_gm.shape[1] else 0.0
        edge_rows = all_edges.loc[all_edges["Gene"].astype(str) == gene]
        causal_rows = causal_network.loc[causal_network["Gene"].astype(str) == gene]
        best_metabolite = ""
        if not edge_rows.empty:
            best_metabolite = str(edge_rows.sort_values(["Pi_gm", "Theta"], ascending=[False, False]).iloc[0]["Metabolite"])
        rows.append(
            {
                "Gene": gene,
                "Pi_g": float(pi_g[g_idx]),
                "MaxPi_gm": max_edge,
                "ConnectedMetabolites": int(causal_rows["Metabolite"].nunique()) if not causal_rows.empty else 0,
                "BestMetabolite": best_metabolite,
                "KnownSaltGene": int(gene in known_set),
            }
        )
    ranking = pd.DataFrame.from_records(rows)
    ranking = ranking.sort_values(
        ["Pi_g", "MaxPi_gm", "ConnectedMetabolites", "Gene"],
        ascending=[False, False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking["Rank"] = np.arange(1, len(ranking) + 1, dtype=int)
    return ranking.loc[:, ["Gene", "Pi_g", "MaxPi_gm", "ConnectedMetabolites", "BestMetabolite", "Rank", "KnownSaltGene"]]


def _validate_known_genes(gene_ranking: pd.DataFrame, known_set: set[str]) -> pd.DataFrame:
    if gene_ranking.empty:
        return pd.DataFrame(
            columns=["K", "Hits", "PrecisionAtK", "RecallAtK", "EnrichmentAtK", "HypergeomP", "KnownGeneMedianRank", "AUPRC"]
        )
    y_true = gene_ranking["Gene"].astype(str).isin(known_set).astype(int).to_numpy()
    scores = gene_ranking["Pi_g"].astype(float).to_numpy()
    n_genes = int(len(gene_ranking))
    n_known = int(y_true.sum())
    auprc = float(average_precision_score(y_true, scores)) if n_known > 0 and n_known < n_genes else np.nan
    known_ranks = gene_ranking.loc[gene_ranking["Gene"].astype(str).isin(known_set), "Rank"].astype(float)
    median_rank = float(known_ranks.median()) if not known_ranks.empty else np.nan
    rows = []
    for k in (20, 50, 100):
        kk = min(int(k), n_genes)
        hits = int(y_true[:kk].sum())
        expected = kk * n_known / n_genes if n_genes else np.nan
        rows.append(
            {
                "K": int(k),
                "Hits": hits,
                "PrecisionAtK": hits / kk if kk else np.nan,
                "RecallAtK": hits / n_known if n_known else np.nan,
                "EnrichmentAtK": (hits / expected) if expected and expected > 0 else np.nan,
                "HypergeomP": float(hypergeom.sf(hits - 1, n_genes, n_known, kk)) if n_known else np.nan,
                "KnownGeneMedianRank": median_rank,
                "AUPRC": auprc,
            }
        )
    return pd.DataFrame.from_records(rows)


def _metabolite_summary(
    tasks: list[FaithTask],
    all_edges: pd.DataFrame,
    causal_network: pd.DataFrame,
    candidate_counts: dict[str, int],
    gamma_v: float,
) -> pd.DataFrame:
    rows = []
    for task in tasks:
        metab = task.metabolite
        edges = all_edges.loc[all_edges["Metabolite"].astype(str) == metab]
        causal = causal_network.loc[causal_network["Metabolite"].astype(str) == metab]
        top_gene = ""
        top_pi = np.nan
        if not edges.empty:
            top = edges.sort_values(["Pi_gm", "Pi_g"], ascending=[False, False], kind="mergesort").iloc[0]
            top_gene = str(top["Gene"])
            top_pi = float(top["Pi_gm"])
        rows.append(
            {
                "Metabolite": metab,
                "CandidateGenes": int(candidate_counts.get(metab, 0)),
                "CandidateEdges": int(len(edges)),
                "CausalEdges": int(len(causal)),
                "TopGene": top_gene,
                "TopPi": top_pi,
                "GammaV": float(gamma_v),
            }
        )
    return pd.DataFrame.from_records(rows)


def run_faith_net(adata: ad.AnnData, config, known_genes: Iterable[str] = ()) -> dict[str, object]:
    """Run the FAITH-Net algorithm on a preprocessed AnnData object."""
    start_time = perf_counter()
    known_set = set(str(gene) for gene in known_genes)
    gene_df = pd.DataFrame(
        np.asarray(adata.X, dtype=np.float32),
        index=adata.obs_names.astype(str),
        columns=adata.var_names.astype(str),
    )
    metab_df = _metabolomics_df(adata)
    gene_mean, metab_mean, gene_var, metab_var, metab_weight = aggregate_replicates_with_variance(
        gene_df,
        metab_df,
        adata.obs,
        eps=float(config.reliability_weight_epsilon),
    )
    pc_df = causal.build_global_expression_pcs(gene_mean, n_pcs=int(config.n_pcs))
    metabolites = [str(name) for name in metab_mean.columns]

    logger.info("FAITH-Net global S_salt/MAS prescreening top %d genes.", FAITH_PRESCREEN_TOP_GENES)
    genes, prescreen_info_all = _global_salt_mas_prescreen(
        gene_mean,
        metab_mean,
        top_k=FAITH_PRESCREEN_TOP_GENES,
    )
    prescreen_info = prescreen_info_all.loc[prescreen_info_all["SelectedGlobalPrescreen"].eq(1)].copy()
    candidate_counts: dict[str, int] = {metabolite: int(len(genes)) for metabolite in metabolites}
    if not genes:
        empty = pd.DataFrame()
        return {
            "metabolite_summary": empty,
            "causal_network": empty,
            "all_edges": empty,
            "gene_ranking": empty,
            "known_gene_validation": empty,
            "gamma_sensitivity": empty,
            "metadata": {
                "algorithm": "FAITH-Net",
                "prescreen_method": "salt_response_lagged_mas_min_rank",
                "prescreen_top_genes": int(FAITH_PRESCREEN_TOP_GENES),
                "model_target": "metabolite_level",
                "gene_lags": list(range(0, int(config.max_lag) + 1)),
                "metabolite_lag1_confounder_retained": True,
                "n_candidate_genes": 0,
            },
        }

    logger.info(
        "FAITH-Net global S_salt/MAS prescreen selected %d genes from %d raw genes.",
        len(genes),
        gene_mean.shape[1],
    )
    base_inputs = (gene_mean, metab_mean, metab_weight, pc_df)
    gamma_v, gamma_vt, gamma_sensitivity = _select_gamma(base_inputs, metabolites, genes, config)
    gamma_t = float(config.faith_gamma_t)
    logger.info("FAITH-Net selected gamma_v=%s, gamma_t=%s, gamma_vt=%s.", gamma_v, gamma_t, gamma_vt)

    tasks = []
    for metabolite in metabolites:
        task = _residualize_and_anchor_task(
            gene_mean,
            metab_mean,
            metab_weight,
            pc_df,
            metabolite,
            genes,
            config,
            gamma_v=gamma_v,
            gamma_t=gamma_t,
            gamma_vt=gamma_vt,
        )
        if task is not None:
            tasks.append(task)
    tasks = _standardize_tasks(tasks)
    if not tasks:
        empty = pd.DataFrame()
        return {
            "metabolite_summary": empty,
            "causal_network": empty,
            "all_edges": empty,
            "gene_ranking": empty,
            "known_gene_validation": empty,
            "gamma_sensitivity": gamma_sensitivity,
            "metadata": {"algorithm": "FAITH-Net", "n_candidate_genes": len(genes), "n_valid_tasks": 0},
        }

    n_genes = len(genes)
    n_metabolites = len(tasks)
    lag_count = int(config.max_lag) + 1
    logger.info("FAITH-Net selecting lambda for target q=%d.", int(config.faith_q))
    lambda1, lambda_path, final_fit = _select_lambda(tasks, n_genes, n_metabolites, lag_count, config)
    logger.info("FAITH-Net selected lambda1=%g.", lambda1)

    logger.info("FAITH-Net running CPSS with B=%d.", int(config.bootstrap))
    pi_g, pi_gm, lag_freq, q_observed = _run_cpss(
        tasks,
        n_genes,
        n_metabolites,
        lag_count,
        lambda1,
        config,
    )
    all_edges, causal_network, gene_ranking = _build_edge_tables(
        tasks,
        genes,
        known_set,
        final_fit,
        pi_g,
        pi_gm,
        lag_freq,
        prescreen_info,
        config,
    )
    known_validation = _validate_known_genes(gene_ranking, known_set)
    metab_summary = _metabolite_summary(tasks, all_edges, causal_network, candidate_counts, gamma_v)
    pfer_bound = float((q_observed**2) / ((2.0 * float(config.faith_pi_thr) - 1.0) * max(1, n_genes)))
    metadata = {
        "algorithm": "FAITH-Net",
        "n_samples": int(adata.n_obs),
        "n_aggregated_timepoints": int(gene_mean.shape[0]),
        "n_genes_raw": int(gene_mean.shape[1]),
        "prescreen_method": "salt_response_lagged_mas_min_rank",
        "prescreen_top_genes": int(FAITH_PRESCREEN_TOP_GENES),
        "model_target": "metabolite_level",
        "gene_lags": list(range(0, int(config.max_lag) + 1)),
        "metabolite_lag1_confounder_retained": True,
        "n_candidate_genes": int(n_genes),
        "n_metabolites": int(n_metabolites),
        "n_candidate_edges": int(len(all_edges)),
        "n_causal_edges": int(len(causal_network)),
        "known_salt_gene_count": int(len(known_set)),
        "known_salt_genes_used_for_candidate_pool": False,
        "known_salt_genes_used_for_scoring": False,
        "gamma_v": float(gamma_v),
        "gamma_t": float(gamma_t),
        "gamma_vt": float(gamma_vt),
        "lambda1": float(lambda1),
        "lambda2": float(lambda1 * float(config.faith_rho2)),
        "lambda3": float(lambda1 * float(config.faith_rho3)),
        "target_q": int(config.faith_q),
        "observed_cpss_q": float(q_observed),
        "pi_thr": float(config.faith_pi_thr),
        "pfer_bound_gene_level": pfer_bound,
        "replicate_variance_retained": True,
        "gene_variance_shape": list(gene_var.shape),
        "metabolite_variance_shape": list(metab_var.shape),
        "runtime_seconds": float(perf_counter() - start_time),
    }
    gamma_sensitivity = gamma_sensitivity.copy()
    gamma_sensitivity["SelectedGammaV"] = float(gamma_v)
    gamma_sensitivity["SelectedGammaVT"] = float(gamma_vt)
    gamma_sensitivity["Lambda1"] = float(lambda1)
    gamma_sensitivity["ObservedCPSSQ"] = float(q_observed)
    gamma_sensitivity["PFERBound"] = float(pfer_bound)

    # Keep the lambda path available in metadata without creating an extra mandated table.
    metadata["lambda_path"] = lambda_path.to_dict(orient="records")
    return {
        "metabolite_summary": metab_summary,
        "causal_network": causal_network,
        "all_edges": all_edges,
        "gene_ranking": gene_ranking,
        "known_gene_validation": known_validation,
        "gamma_sensitivity": gamma_sensitivity,
        "metadata": metadata,
    }


__all__ = ["load_known_genes", "run_faith_net", "fit_tree_guided_multitask"]
