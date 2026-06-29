from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from . import causal
from .temporal import aggregate_replicates_with_variance, compute_delta_y
from .utils import get_logger

logger = get_logger()

ENV_ORDER = ("HS", "HC", "JS", "JC")
EPS = 1e-10


@dataclass(frozen=True)
class GroupLassoFit:
    beta: np.ndarray
    selected: np.ndarray
    lambda_value: float
    n_selected: int


def load_known_genes(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    gene_path = Path(path)
    if not gene_path.exists():
        raise FileNotFoundError(f"Known salt gene file not found: {gene_path}")
    genes: set[str] = set()
    for line_idx, line in enumerate(gene_path.read_text(encoding="utf-8-sig").splitlines()):
        clean = line.strip().split(",")[0].strip()
        if clean and not clean.startswith("#"):
            if line_idx == 0 and clean.lower() in {"gene", "genes", "geneid", "gene_id", "knownsaltgene"}:
                continue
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


def _safe_abs_corr_vector(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] < 3:
        return np.zeros(X_arr.shape[1] if X_arr.ndim == 2 else 0, dtype=float)

    X_centered = X_arr - np.nanmean(X_arr, axis=0, keepdims=True)
    y_centered = y_arr - np.nanmean(y_arr)
    x_norm = np.sqrt(np.nansum(X_centered**2, axis=0))
    y_norm = float(np.sqrt(np.nansum(y_centered**2)))
    denom = x_norm * y_norm
    corr = np.zeros(X_arr.shape[1], dtype=float)
    valid = np.isfinite(denom) & (denom > 0)
    if np.any(valid):
        corr[valid] = np.nansum(X_centered[:, valid] * y_centered[:, None], axis=0) / denom[valid]
    return np.abs(np.clip(np.nan_to_num(corr, nan=0.0), -1.0, 1.0))


def _build_aoi_confounders(sample_df: pd.DataFrame, pc_df: pd.DataFrame) -> pd.DataFrame:
    """Build C = [time, time^2, y_lag1, PCs].

    AOI-Net deliberately keeps variety/treatment/environment out of C because
    those exogenous design factors are the anchor A.
    """
    work = sample_df.reset_index(drop=True)
    confounders = pd.DataFrame(index=work.index)
    time = work["time"].astype(float)
    confounders["time"] = time
    confounders["time2"] = time**2
    confounders["y_lag1"] = work["y_lag1"].astype(float)

    if pc_df.shape[1] > 0:
        pc_rows = []
        for row in work.itertuples(index=False):
            key = (str(row.environment), int(row.time))
            pc_rows.append(pc_df.loc[key].to_numpy(dtype=float) if key in pc_df.index else np.zeros(pc_df.shape[1]))
        pc_values = np.vstack(pc_rows)
        for idx, column in enumerate(pc_df.columns):
            confounders[str(column)] = pc_values[:, idx]

    return confounders.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def _build_stacked_lag_design(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metab_weight: pd.DataFrame,
    metabolite: str,
    genes: list[str],
    max_lag: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, object]] = []
    x_rows: list[np.ndarray] = []
    lag_range = range(1, int(max_lag) + 1)

    for environment, delta_env in metab_delta.groupby(level="environment", sort=False):
        times = delta_env.droplevel("environment").index.astype(int).tolist()
        variety = str(environment)[0] if str(environment) else ""
        treatment = str(environment)[1] if len(str(environment)) > 1 else ""
        for time in times:
            y_key = (str(environment), int(time))
            y_lag_key = (str(environment), int(time) - 1)
            lag_keys = [(str(environment), int(time) - lag) for lag in lag_range]
            if y_lag_key not in metab_mean.index or any(key not in gene_mean.index for key in lag_keys):
                continue
            rows.append(
                {
                    "environment": str(environment),
                    "variety": variety,
                    "treatment": treatment,
                    "time": int(time),
                    "metabolite": str(metabolite),
                    "y_delta": float(metab_delta.loc[y_key, metabolite]),
                    "y_lag1": float(metab_mean.loc[y_lag_key, metabolite]),
                    "weight": float(metab_weight.loc[y_key, metabolite]) if y_key in metab_weight.index else 1.0,
                }
            )
            lag_blocks = [gene_mean.loc[key, genes].to_numpy(dtype=float) for key in lag_keys]
            x_rows.append(np.vstack(lag_blocks).T.reshape(-1))

    if not rows:
        return pd.DataFrame(), np.empty((0, len(genes) * int(max_lag)), dtype=float)
    return pd.DataFrame(rows), np.vstack(x_rows)


def _prescreen_candidate_genes(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metab_weight: pd.DataFrame,
    pc_df: pd.DataFrame,
    metabolite: str,
    *,
    max_lag: int,
    top_k: int,
    known_genes: set[str],
    model_type: str,
) -> pd.DataFrame:
    genes = [str(gene) for gene in gene_mean.columns]
    sample_df, X = _build_stacked_lag_design(
        gene_mean,
        metab_mean,
        metab_delta,
        metab_weight,
        metabolite,
        genes,
        max_lag,
    )
    if sample_df.empty:
        return pd.DataFrame(columns=["Gene", "PrescreenScore", "KnownSaltGene"])

    C = _build_aoi_confounders(sample_df, pc_df)
    weights = sample_df["weight"].to_numpy(dtype=float)
    y_tilde, X_tilde = causal.residualize_matrix_crossfit(
        sample_df["y_delta"].to_numpy(dtype=float),
        X,
        C,
        sample_df["environment"].to_numpy(dtype=str),
        weights=weights,
        model_type=model_type,
    )
    corr = _safe_abs_corr_vector(X_tilde, y_tilde).reshape(len(genes), int(max_lag))
    scores = np.max(corr, axis=1)
    order = np.lexsort((np.asarray(genes, dtype=object), -scores))
    keep = order[: min(int(top_k), len(genes))]
    records = [
        {
            "Gene": genes[idx],
            "PrescreenScore": float(scores[idx]),
            "KnownSaltGene": int(genes[idx] in known_genes),
        }
        for idx in keep
    ]
    return pd.DataFrame.from_records(records)


def _anchor_transform_array(values: np.ndarray, env: np.ndarray, gamma: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    env_arr = np.asarray(env, dtype=str).reshape(-1)
    transformed = np.zeros_like(arr, dtype=float)
    root_gamma = float(np.sqrt(float(gamma)))

    if arr.ndim == 1:
        transformed[:] = arr
        for environment in np.unique(env_arr):
            mask = env_arr == environment
            mean = float(np.nanmean(arr[mask])) if np.any(mask) else 0.0
            transformed[mask] = (arr[mask] - mean) + root_gamma * mean
        return transformed

    transformed[:, :] = arr
    for environment in np.unique(env_arr):
        mask = env_arr == environment
        if not np.any(mask):
            continue
        mean = np.nanmean(arr[mask], axis=0, keepdims=True)
        transformed[mask] = (arr[mask] - mean) + root_gamma * mean
    return transformed


def _anchor_transform(
    y: np.ndarray,
    X: np.ndarray,
    env: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    return _anchor_transform_array(y, env, gamma), _anchor_transform_array(X, env, gamma)


def _weighted_standardize(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    w = w / (float(np.mean(w)) + EPS)
    w_sum = float(np.sum(w)) + EPS

    x_mean = np.sum(X_arr * w[:, None], axis=0) / w_sum
    y_mean = float(np.sum(y_arr * w) / w_sum)
    X_centered = X_arr - x_mean[None, :]
    y_centered = y_arr - y_mean
    x_scale = np.sqrt(np.sum(w[:, None] * X_centered**2, axis=0) / w_sum)
    x_scale = np.where(np.isfinite(x_scale) & (x_scale > EPS), x_scale, 1.0)
    return X_centered / x_scale[None, :], y_centered, x_scale, x_mean, y_mean


def _lambda_max_group(X: np.ndarray, y: np.ndarray, weights: np.ndarray, max_lag: int) -> float:
    Xs, yc, _scale, _mean, _y_mean = _weighted_standardize(X, y, weights)
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    w = w / (float(np.mean(w)) + EPS)
    sqrt_w = np.sqrt(w)
    Xw = Xs * sqrt_w[:, None]
    yw = yc * sqrt_w
    grad0 = -(2.0 / max(1, Xw.shape[0])) * (Xw.T @ yw)
    grouped = grad0.reshape(-1, int(max_lag))
    return float(np.max(np.linalg.norm(grouped, axis=1))) if grouped.size else 0.0


def _fit_group_lasso(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    *,
    max_lag: int,
    lambda_value: float,
    max_iter: int,
    tol: float,
) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    if X_arr.size == 0 or X_arr.shape[0] < 2:
        return np.zeros(X_arr.shape[1] if X_arr.ndim == 2 else 0, dtype=float)

    Xs, yc, x_scale, _x_mean, _y_mean = _weighted_standardize(X_arr, y_arr, weights)
    w = np.asarray(weights, dtype=float).reshape(-1)
    w = np.where(np.isfinite(w) & (w > 0), w, 1.0)
    w = w / (float(np.mean(w)) + EPS)
    sqrt_w = np.sqrt(w)
    Xw = Xs * sqrt_w[:, None]
    yw = yc * sqrt_w
    n = max(1, Xw.shape[0])

    try:
        spectral = float(np.linalg.norm(Xw, ord=2) ** 2)
    except np.linalg.LinAlgError:
        spectral = float(np.sum(Xw**2))
    lipschitz = max((2.0 / n) * spectral, EPS)
    step = 1.0 / lipschitz
    beta = np.zeros(Xw.shape[1], dtype=float)
    lag = int(max_lag)

    for _ in range(int(max_iter)):
        residual = Xw @ beta - yw
        grad = (2.0 / n) * (Xw.T @ residual)
        proposal = beta - step * grad
        grouped = proposal.reshape(-1, lag)
        norms = np.linalg.norm(grouped, axis=1)
        shrink = np.maximum(0.0, 1.0 - (step * float(lambda_value)) / (norms + EPS))
        next_beta = (grouped * shrink[:, None]).reshape(-1)
        if np.linalg.norm(next_beta - beta) <= float(tol) * (np.linalg.norm(beta) + 1.0):
            beta = next_beta
            break
        beta = next_beta

    return beta / x_scale


def _select_groups(beta: np.ndarray, max_lag: int, threshold: float = 1e-8) -> np.ndarray:
    if beta.size == 0:
        return np.zeros(0, dtype=bool)
    grouped = np.asarray(beta, dtype=float).reshape(-1, int(max_lag))
    return np.linalg.norm(grouped, axis=1) > float(threshold)


def _fit_group_lasso_for_target_q(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    *,
    max_lag: int,
    target_q: int,
    lambda_grid_size: int,
    max_iter: int,
    tol: float,
) -> GroupLassoFit:
    n_groups = X.shape[1] // int(max_lag) if X.ndim == 2 and X.shape[1] else 0
    if n_groups == 0:
        return GroupLassoFit(beta=np.zeros(0), selected=np.zeros(0, dtype=bool), lambda_value=0.0, n_selected=0)

    lam_max = _lambda_max_group(X, y, weights, max_lag)
    if not np.isfinite(lam_max) or lam_max <= EPS:
        beta = np.zeros(X.shape[1], dtype=float)
        return GroupLassoFit(beta=beta, selected=np.zeros(n_groups, dtype=bool), lambda_value=0.0, n_selected=0)

    grid = lam_max * np.geomspace(1.0, 0.02, num=max(3, int(lambda_grid_size)))
    best: GroupLassoFit | None = None
    target = max(1, min(int(target_q), n_groups))
    for lam in grid:
        beta = _fit_group_lasso(
            X,
            y,
            weights,
            max_lag=max_lag,
            lambda_value=float(lam),
            max_iter=max_iter,
            tol=tol,
        )
        selected = _select_groups(beta, max_lag)
        fit = GroupLassoFit(
            beta=beta,
            selected=selected,
            lambda_value=float(lam),
            n_selected=int(selected.sum()),
        )
        if best is None:
            best = fit
            continue
        current_key = (abs(fit.n_selected - target), fit.n_selected > target, -fit.lambda_value)
        best_key = (abs(best.n_selected - target), best.n_selected > target, -best.lambda_value)
        if current_key < best_key:
            best = fit

    assert best is not None
    return best


def _heldout_invariance_ratio(residual: np.ndarray) -> float:
    r = np.asarray(residual, dtype=float).reshape(-1)
    if r.size == 0:
        return 0.0
    env_mean = float(np.nanmean(r))
    numerator = float(np.sum(np.full_like(r, env_mean) ** 2))
    denominator = float(np.sum(r**2)) + EPS
    return numerator / denominator


def _select_gamma_by_invariance(
    X_tilde: np.ndarray,
    y_tilde: np.ndarray,
    env: np.ndarray,
    weights: np.ndarray,
    *,
    gamma_grid: tuple[float, ...],
    max_lag: int,
    target_q: int,
    lambda_grid_size: int,
    max_iter: int,
    tol: float,
) -> tuple[float, pd.DataFrame]:
    env_arr = np.asarray(env, dtype=str).reshape(-1)
    records: list[dict[str, float]] = []

    for gamma in gamma_grid:
        inv_values: list[float] = []
        mse_values: list[float] = []
        for held_env in np.unique(env_arr):
            test = env_arr == held_env
            train = ~test
            if train.sum() < 6 or test.sum() < 2:
                continue
            train_y, train_X = _anchor_transform(y_tilde[train], X_tilde[train], env_arr[train], float(gamma))
            fit = _fit_group_lasso_for_target_q(
                train_X,
                train_y,
                weights[train],
                max_lag=max_lag,
                target_q=target_q,
                lambda_grid_size=lambda_grid_size,
                max_iter=max_iter,
                tol=tol,
            )
            residual = y_tilde[test] - X_tilde[test] @ fit.beta
            inv_values.append(_heldout_invariance_ratio(residual))
            mse_values.append(float(np.mean(residual**2)))

        records.append(
            {
                "Gamma": float(gamma),
                "Invariance": float(np.mean(inv_values)) if inv_values else np.inf,
                "HeldoutMSE": float(np.mean(mse_values)) if mse_values else np.inf,
            }
        )

    diagnostics = pd.DataFrame.from_records(records)
    if diagnostics.empty:
        return float(gamma_grid[0]), diagnostics
    finite = diagnostics.replace([np.inf, -np.inf], np.nan).dropna(subset=["Invariance", "HeldoutMSE"])
    if finite.empty:
        return float(gamma_grid[0]), diagnostics

    min_mse = float(finite["HeldoutMSE"].min())
    admissible = finite.loc[finite["HeldoutMSE"] <= min_mse * 1.5 + EPS]
    chosen = admissible.sort_values(["Invariance", "HeldoutMSE", "Gamma"], kind="mergesort").iloc[0]
    return float(chosen["Gamma"]), diagnostics


def _run_cpss(
    X: np.ndarray,
    y: np.ndarray,
    env: np.ndarray,
    weights: np.ndarray,
    *,
    max_lag: int,
    target_q: int,
    lambda_grid_size: int,
    max_iter: int,
    tol: float,
    repeats: int,
    random_state: int,
) -> tuple[np.ndarray, float]:
    n_rows = X.shape[0]
    n_groups = X.shape[1] // int(max_lag)
    if n_rows < 4 or n_groups == 0:
        return np.zeros(n_groups, dtype=float), 0.0

    rng = np.random.default_rng(int(random_state))
    counts = np.zeros(n_groups, dtype=float)
    selected_sizes: list[int] = []
    repeats = max(1, int(repeats))

    for _ in range(repeats):
        permutation = rng.permutation(n_rows)
        half = n_rows // 2
        split_indices = (permutation[:half], permutation[half:])
        for idx in split_indices:
            if idx.size < 3:
                continue
            fit = _fit_group_lasso_for_target_q(
                X[idx],
                y[idx],
                weights[idx],
                max_lag=max_lag,
                target_q=target_q,
                lambda_grid_size=lambda_grid_size,
                max_iter=max_iter,
                tol=tol,
            )
            counts += fit.selected.astype(float)
            selected_sizes.append(fit.n_selected)

    denominator = max(1, len(selected_sizes))
    return counts / float(denominator), float(np.mean(selected_sizes)) if selected_sizes else 0.0


def _pfer_threshold(q: float, p: int, target_pfer: float, configured_pi: float | None) -> tuple[float, float]:
    if configured_pi is not None:
        pi_thr = float(configured_pi)
    else:
        ratio = (float(q) ** 2) / (max(1, int(p)) * max(float(target_pfer), EPS))
        pi_thr = 0.5 * (1.0 + ratio)
        pi_thr = max(0.75, pi_thr)
    pi_thr = float(np.clip(pi_thr, 0.51, 0.99))
    pfer_bound = (float(q) ** 2) / ((2.0 * pi_thr - 1.0) * max(1, int(p)))
    return pi_thr, float(pfer_bound)


def _environment_theta_diagnostics(
    X_tilde: np.ndarray,
    y_tilde: np.ndarray,
    weights: np.ndarray,
    env: np.ndarray,
    beta: np.ndarray,
    gene_idx: int,
    best_lag: int,
    max_lag: int,
) -> dict[str, float]:
    column = int(gene_idx) * int(max_lag) + (int(best_lag) - 1)
    x = X_tilde[:, column]
    env_arr = np.asarray(env, dtype=str)
    result: dict[str, float] = {}
    for environment in ENV_ORDER:
        mask = env_arr == environment
        if mask.sum() < 2:
            result[f"Theta_{environment}"] = 0.0
            continue
        w = weights[mask]
        denom = float(np.sum(w * x[mask] * x[mask]) + 1e-6)
        theta = float(np.sum(w * x[mask] * y_tilde[mask]) / denom) if denom > 0 else 0.0
        result[f"Theta_{environment}"] = theta
    if not result:
        _ = beta
    return result


def _sign_label(theta: float) -> str:
    if theta > 0:
        return "positive"
    if theta < 0:
        return "negative"
    return "zero"


def _summaries(
    all_edges: pd.DataFrame,
    causal_network: pd.DataFrame,
    known_genes: set[str],
    metabolite_params: pd.DataFrame,
    *,
    gene_score_support_weight: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if all_edges.empty:
        empty_metab = pd.DataFrame(
            columns=["Metabolite", "CandidateGenes", "CandidateEdges", "CausalEdges", "TopGene", "TopPi"]
        )
        empty_gene = pd.DataFrame(
            columns=[
                "Rank",
                "Gene",
                "GeneScore",
                "MaxPi",
                "SumPi",
                "CausalMetaboliteCount",
                "BestMetabolite",
                "KnownSaltGene",
            ]
        )
        empty_validation = pd.DataFrame(
            columns=["K", "Hits", "PrecisionAtK", "RecallAtK", "EnrichmentAtK", "HypergeomP", "KnownMedianRank"]
        )
        return empty_metab, empty_gene, empty_validation

    top_edges = all_edges.sort_values(["Metabolite", "Pi", "AbsTheta", "Gene"], ascending=[True, False, False, True], kind="mergesort")
    top_by_metab = top_edges.drop_duplicates("Metabolite").set_index("Metabolite")
    metabolite_index = pd.Index(sorted(all_edges["Metabolite"].astype(str).unique()), name="Metabolite")
    metabolite_summary = pd.DataFrame(index=metabolite_index)
    metabolite_summary["CandidateGenes"] = all_edges.groupby("Metabolite")["Gene"].nunique().reindex(metabolite_index).fillna(0).astype(int)
    metabolite_summary["CandidateEdges"] = all_edges.groupby("Metabolite").size().reindex(metabolite_index).fillna(0).astype(int)
    metabolite_summary["CausalEdges"] = (
        causal_network.groupby("Metabolite").size().reindex(metabolite_index).fillna(0).astype(int)
        if not causal_network.empty
        else 0
    )
    metabolite_summary["TopGene"] = top_by_metab["Gene"].reindex(metabolite_index).fillna("")
    metabolite_summary["TopPi"] = top_by_metab["Pi"].reindex(metabolite_index).fillna(np.nan)
    if not metabolite_params.empty:
        params = metabolite_params.set_index("Metabolite")
        for column in ["Gamma", "Lambda", "PiThreshold", "PFERBound", "MeanSelectedQ"]:
            metabolite_summary[column] = params[column].reindex(metabolite_index)
    metabolite_summary = metabolite_summary.reset_index()

    grouped = all_edges.groupby("Gene", sort=True)
    max_pi = grouped["Pi"].max()
    sum_pi = grouped["Pi"].sum()
    gene_score = max_pi + float(gene_score_support_weight) * (1.0 - np.exp(-sum_pi))
    gene_summary = pd.DataFrame(
        {
            "Gene": gene_score.index.astype(str),
            "GeneScore": gene_score.to_numpy(dtype=float),
            "MaxPi": max_pi.reindex(gene_score.index).to_numpy(dtype=float),
            "SumPi": sum_pi.reindex(gene_score.index).to_numpy(dtype=float),
        }
    ).set_index("Gene")
    causal_counts = causal_network.groupby("Gene")["Metabolite"].nunique() if not causal_network.empty else pd.Series(dtype=int)
    gene_summary["CausalMetaboliteCount"] = causal_counts.reindex(gene_summary.index).fillna(0).astype(int)
    best_by_gene = all_edges.sort_values(["Gene", "Pi", "AbsTheta"], ascending=[True, False, False], kind="mergesort").drop_duplicates("Gene")
    gene_summary["BestMetabolite"] = best_by_gene.set_index("Gene")["Metabolite"].reindex(gene_summary.index).fillna("")
    gene_summary["KnownSaltGene"] = gene_summary.index.astype(str).isin(known_genes).astype(int)
    gene_summary = (
        gene_summary.reset_index()
        .sort_values(["GeneScore", "MaxPi", "Gene"], ascending=[False, False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    gene_summary.insert(0, "Rank", np.arange(1, len(gene_summary) + 1))

    known_count = int(len(known_genes))
    total_genes = int(len(gene_summary))
    known_ranks = gene_summary.loc[gene_summary["KnownSaltGene"].eq(1), "Rank"].to_numpy(dtype=float)
    median_rank = float(np.median(known_ranks)) if known_ranks.size else np.nan
    validation_rows: list[dict[str, float | int]] = []
    for k in (20, 50, 100):
        cutoff = min(int(k), total_genes)
        top = gene_summary.head(cutoff)
        hits = int(top["KnownSaltGene"].sum())
        expected = cutoff * known_count / total_genes if total_genes else np.nan
        p_value = (
            float(hypergeom.sf(hits - 1, total_genes, known_count, cutoff))
            if total_genes and known_count and cutoff and hits > 0
            else (1.0 if total_genes else np.nan)
        )
        validation_rows.append(
            {
                "K": int(k),
                "Hits": hits,
                "PrecisionAtK": hits / cutoff if cutoff else np.nan,
                "RecallAtK": hits / known_count if known_count else np.nan,
                "EnrichmentAtK": hits / expected if expected and np.isfinite(expected) else np.nan,
                "HypergeomP": p_value,
                "KnownMedianRank": median_rank,
            }
        )

    return metabolite_summary, gene_summary, pd.DataFrame.from_records(validation_rows)


def run_aoinet(adata: ad.AnnData, config, known_genes: Iterable[str] = ()) -> dict[str, object]:
    """Run AOI-Net: DML residualization, anchor group-Lasso, and CPSS."""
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
    metab_delta = compute_delta_y(metab_mean)
    pc_df = causal.build_global_expression_pcs(gene_mean, n_pcs=int(config.n_pcs))

    all_edge_rows: list[dict[str, object]] = []
    metabolite_param_rows: list[dict[str, object]] = []
    gamma_diagnostics: list[pd.DataFrame] = []
    metabolite_names = [str(name) for name in metab_mean.columns]
    logger.info("Running AOI-Net on %d metabolites.", len(metabolite_names))

    for metab_idx, metabolite in enumerate(metabolite_names):
        start = perf_counter()
        candidates = _prescreen_candidate_genes(
            gene_mean,
            metab_mean,
            metab_delta,
            metab_weight,
            pc_df,
            metabolite,
            max_lag=int(config.max_lag),
            top_k=int(config.prescreen_top_k),
            known_genes=known_set,
            model_type=config.orthogonal_model,
        )
        if candidates.empty:
            logger.info("AOI-Net metabolite %d/%d %s: no candidates.", metab_idx + 1, len(metabolite_names), metabolite)
            continue

        candidate_genes = candidates["Gene"].astype(str).tolist()
        candidate_info = candidates.set_index("Gene")
        sample_df, X = _build_stacked_lag_design(
            gene_mean,
            metab_mean,
            metab_delta,
            metab_weight,
            metabolite,
            candidate_genes,
            int(config.max_lag),
        )
        if sample_df.empty or sample_df["environment"].nunique() < 2 or len(sample_df) < 6:
            logger.info(
                "AOI-Net metabolite %d/%d %s: insufficient lagged samples after prescreen.",
                metab_idx + 1,
                len(metabolite_names),
                metabolite,
            )
            continue

        C = _build_aoi_confounders(sample_df, pc_df)
        weights = sample_df["weight"].to_numpy(dtype=float)
        env = sample_df["environment"].to_numpy(dtype=str)
        y_tilde, X_tilde = causal.residualize_matrix_crossfit(
            sample_df["y_delta"].to_numpy(dtype=float),
            X,
            C,
            env,
            weights=weights,
            model_type=config.orthogonal_model,
        )

        gamma, gamma_diag = _select_gamma_by_invariance(
            X_tilde,
            y_tilde,
            env,
            weights,
            gamma_grid=tuple(float(value) for value in config.gamma_grid),
            max_lag=int(config.max_lag),
            target_q=int(config.target_q),
            lambda_grid_size=int(config.lambda_grid_size),
            max_iter=int(config.group_lasso_max_iter),
            tol=float(config.group_lasso_tol),
        )
        if not gamma_diag.empty:
            diag = gamma_diag.copy()
            diag.insert(0, "Metabolite", metabolite)
            gamma_diagnostics.append(diag)

        y_anchor, X_anchor = _anchor_transform(y_tilde, X_tilde, env, gamma)
        full_fit = _fit_group_lasso_for_target_q(
            X_anchor,
            y_anchor,
            weights,
            max_lag=int(config.max_lag),
            target_q=int(config.target_q),
            lambda_grid_size=int(config.lambda_grid_size),
            max_iter=int(config.group_lasso_max_iter),
            tol=float(config.group_lasso_tol),
        )
        pi, mean_q = _run_cpss(
            X_anchor,
            y_anchor,
            env,
            weights,
            max_lag=int(config.max_lag),
            target_q=int(config.target_q),
            lambda_grid_size=int(config.lambda_grid_size),
            max_iter=int(config.group_lasso_max_iter),
            tol=float(config.group_lasso_tol),
            repeats=int(config.cpss_repeats),
            random_state=int(config.random_state) + metab_idx * 1009,
        )
        pi_thr, pfer_bound = _pfer_threshold(
            mean_q,
            len(candidate_genes),
            float(config.target_pfer),
            config.pi_threshold,
        )

        beta_by_gene = full_fit.beta.reshape(len(candidate_genes), int(config.max_lag))
        metabolite_param_rows.append(
            {
                "Metabolite": metabolite,
                "CandidateGenes": len(candidate_genes),
                "Gamma": float(gamma),
                "Lambda": float(full_fit.lambda_value),
                "PiThreshold": float(pi_thr),
                "PFERBound": float(pfer_bound),
                "MeanSelectedQ": float(mean_q),
            }
        )

        for gene_idx, gene in enumerate(candidate_genes):
            lag_coefficients = beta_by_gene[gene_idx]
            best_offset = int(np.argmax(np.abs(lag_coefficients)))
            best_lag = best_offset + 1
            theta = float(lag_coefficients[best_offset])
            diagnostics = _environment_theta_diagnostics(
                X_tilde,
                y_tilde,
                weights,
                env,
                full_fit.beta,
                gene_idx,
                best_lag,
                int(config.max_lag),
            )
            all_edge_rows.append(
                {
                    "Gene": gene,
                    "Metabolite": metabolite,
                    "Direction": f"{gene}(t-{best_lag}) -> {metabolite}(t)",
                    "BestLag": int(best_lag),
                    "Theta": theta,
                    "AbsTheta": abs(theta),
                    "Sign": _sign_label(theta),
                    "Pi": float(pi[gene_idx]) if gene_idx < len(pi) else 0.0,
                    "Gamma": float(gamma),
                    "Lambda": float(full_fit.lambda_value),
                    "PiThreshold": float(pi_thr),
                    "PFERBound": float(pfer_bound),
                    "MeanSelectedQ": float(mean_q),
                    "PrescreenScore": float(candidate_info.loc[gene, "PrescreenScore"]),
                    "KnownSaltGene": int(candidate_info.loc[gene, "KnownSaltGene"]),
                    **diagnostics,
                }
            )

        logger.info(
            "AOI-Net metabolite %d/%d %s: %d candidates, gamma=%s, pi_thr=%.3f in %.2fs.",
            metab_idx + 1,
            len(metabolite_names),
            metabolite,
            len(candidate_genes),
            gamma,
            pi_thr,
            perf_counter() - start,
        )

    all_edges = pd.DataFrame(all_edge_rows)
    if not all_edges.empty:
        all_edges = all_edges.sort_values(
            ["Metabolite", "Pi", "AbsTheta", "Gene"],
            ascending=[True, False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)
    else:
        all_edges = pd.DataFrame(
            columns=[
                "Gene",
                "Metabolite",
                "Direction",
                "BestLag",
                "Theta",
                "AbsTheta",
                "Sign",
                "Pi",
                "Theta_HS",
                "Theta_HC",
                "Theta_JS",
                "Theta_JC",
                "PrescreenScore",
                "KnownSaltGene",
            ]
        )

    causal_network = all_edges.loc[all_edges["Pi"].astype(float) >= all_edges["PiThreshold"].astype(float)].copy() if not all_edges.empty else all_edges.copy()
    if not causal_network.empty:
        causal_network = causal_network.sort_values(
            ["Metabolite", "Pi", "AbsTheta", "Gene"],
            ascending=[True, False, False, True],
            kind="mergesort",
        ).reset_index(drop=True)

    metabolite_params = pd.DataFrame.from_records(metabolite_param_rows)
    metabolite_summary, gene_summary, known_validation = _summaries(
        all_edges,
        causal_network,
        known_set,
        metabolite_params,
        gene_score_support_weight=float(config.gene_score_support_weight),
    )
    gamma_diagnostics_df = pd.concat(gamma_diagnostics, ignore_index=True) if gamma_diagnostics else pd.DataFrame()

    metadata = {
        "algorithm": "AOI-Net",
        "n_samples": int(adata.n_obs),
        "n_aggregated_timepoints": int(gene_mean.shape[0]),
        "n_genes": int(gene_mean.shape[1]),
        "n_metabolites": int(metab_mean.shape[1]),
        "n_candidate_edges": int(len(all_edges)),
        "n_causal_edges": int(len(causal_network)),
        "known_salt_gene_count": int(len(known_set)),
        "known_salt_genes_used_for_candidate_pool": False,
        "known_salt_genes_used_for_scoring": False,
        "replicate_variance_retained": True,
        "gene_variance_shape": list(gene_var.shape),
        "metabolite_variance_shape": list(metab_var.shape),
        "gamma_grid": [float(value) for value in config.gamma_grid],
        "target_q": int(config.target_q),
        "target_pfer": float(config.target_pfer),
        "cpss_repeats": int(config.cpss_repeats),
    }
    return {
        "metabolite_summary": metabolite_summary,
        "causal_network": causal_network,
        "all_edges": all_edges,
        "gene_summary": gene_summary,
        "known_gene_validation": known_validation,
        "gamma_diagnostics": gamma_diagnostics_df,
        "metabolite_parameters": metabolite_params,
        "metadata": metadata,
    }


__all__ = [
    "load_known_genes",
    "run_aoinet",
]
