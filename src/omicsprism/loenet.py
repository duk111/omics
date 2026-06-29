from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Iterable

import anndata as ad
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression

from . import causal
from .env_gate import assign_env_type
from .temporal import aggregate_replicates_with_variance, compute_delta_y
from .utils import get_logger

logger = get_logger()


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


def _safe_abs_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if valid.sum() < 3 or np.nanstd(x_arr[valid], ddof=1) == 0 or np.nanstd(y_arr[valid], ddof=1) == 0:
        return 0.0
    try:
        value = pearsonr(x_arr[valid], y_arr[valid]).statistic if method == "pearson" else spearmanr(x_arr[valid], y_arr[valid]).statistic
    except Exception:
        return 0.0
    return float(abs(0.0 if not np.isfinite(value) else value))


def _top_from_scores(scores: dict[str, float], top_k: int) -> set[str]:
    ordered = sorted(scores.items(), key=lambda item: (-float(item[1]), item[0]))
    return {gene for gene, _score in ordered[: max(1, int(top_k))]}


def _abs_corr_vector(X: np.ndarray, y: np.ndarray) -> np.ndarray:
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


def _lagged_matrix_for_metabolite(
    gene_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metabolite: str,
    lag: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_rows: list[np.ndarray] = []
    y_values: list[float] = []
    for environment, delta_env in metab_delta.groupby(level="environment", sort=False):
        times = delta_env.droplevel("environment").index.astype(int).tolist()
        for time in times:
            x_key = (environment, int(time) - int(lag))
            y_key = (environment, int(time))
            if x_key not in gene_mean.index:
                continue
            x_rows.append(gene_mean.loc[x_key].to_numpy(dtype=float))
            y_values.append(float(metab_delta.loc[y_key, metabolite]))
    if not x_rows:
        return np.empty((0, gene_mean.shape[1]), dtype=float), np.empty(0, dtype=float)
    return np.vstack(x_rows), np.asarray(y_values, dtype=float)


def _lagged_design_for_candidates(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metab_weight: pd.DataFrame,
    metabolite: str,
    candidate_genes: list[str],
    lag: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[dict[str, object]] = []
    x_rows: list[np.ndarray] = []
    for environment, delta_env in metab_delta.groupby(level="environment", sort=False):
        times = delta_env.droplevel("environment").index.astype(int).tolist()
        variety = str(environment)[0]
        treatment = str(environment)[1] if len(str(environment)) > 1 else ""
        for time in times:
            y_key = (environment, int(time))
            x_key = (environment, int(time) - int(lag))
            y_lag_key = (environment, int(time) - 1)
            if x_key not in gene_mean.index or y_lag_key not in metab_mean.index:
                continue
            rows.append(
                {
                    "environment": str(environment),
                    "variety": variety,
                    "treatment": treatment,
                    "time": int(time),
                    "lag": int(lag),
                    "metabolite": str(metabolite),
                    "y_delta": float(metab_delta.loc[y_key, metabolite]),
                    "y_lag1": float(metab_mean.loc[y_lag_key, metabolite]),
                    "weight": float(metab_weight.loc[y_key, metabolite]) if y_key in metab_weight.index else 1.0,
                }
            )
            x_rows.append(gene_mean.loc[x_key, candidate_genes].to_numpy(dtype=float))

    if not rows:
        return pd.DataFrame(), np.empty((0, len(candidate_genes)), dtype=float)
    return pd.DataFrame(rows), np.vstack(x_rows)


def _salt_response_scores(
    gene_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metabolite: str,
) -> dict[str, float]:
    x_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    environments = set(gene_mean.index.get_level_values("environment").astype(str))
    for variety in ["H", "J"]:
        salt_env = f"{variety}S"
        ctrl_env = f"{variety}C"
        if salt_env not in environments or ctrl_env not in environments:
            continue

        salt_gene = gene_mean.xs(salt_env, level="environment")
        ctrl_gene = gene_mean.xs(ctrl_env, level="environment")
        salt_y = metab_delta.xs(salt_env, level="environment")[metabolite]
        ctrl_y = metab_delta.xs(ctrl_env, level="environment")[metabolite]
        common_times = salt_y.index.intersection(ctrl_y.index).intersection(salt_gene.index).intersection(ctrl_gene.index)
        if len(common_times) == 0:
            continue

        x_blocks.append(
            salt_gene.loc[common_times].to_numpy(dtype=float)
            - ctrl_gene.loc[common_times].to_numpy(dtype=float)
        )
        y_blocks.append(
            salt_y.loc[common_times].to_numpy(dtype=float)
            - ctrl_y.loc[common_times].to_numpy(dtype=float)
        )

    gene_names = [str(gene) for gene in gene_mean.columns]
    if not x_blocks:
        return {gene: 0.0 for gene in gene_names}

    scores = _abs_corr_vector(np.vstack(x_blocks), np.concatenate(y_blocks))
    return {gene: float(score) for gene, score in zip(gene_names, scores)}


def _limit_candidate_table(candidate_df: pd.DataFrame, max_candidate_genes: int) -> pd.DataFrame:
    if candidate_df.empty or len(candidate_df) <= int(max_candidate_genes):
        return candidate_df

    work = candidate_df.copy()
    work["_EvidenceScore"] = (
        10.0 * work["ScreenSupportCount"].astype(float)
        + work["StaticCorrScore"].astype(float)
        + work["LagCorrScore"].astype(float)
        + work["LagMIScore"].astype(float)
        + work["SaltResponseScore"].astype(float)
    )
    ranked = work.sort_values(
        ["_EvidenceScore", "Gene"],
        ascending=[False, True],
        kind="mergesort",
    )
    limited = ranked.head(int(max_candidate_genes))
    return limited.drop(columns=["_EvidenceScore"]).sort_values("Gene", kind="mergesort").reset_index(drop=True)


def select_candidate_genes(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metabolite: str,
    *,
    max_lag: int,
    candidate_top_corr: int,
    candidate_top_lag: int,
    candidate_top_mi: int,
    max_candidate_genes: int,
    known_genes: Iterable[str] = (),
) -> pd.DataFrame:
    """Build the LOENet candidate pool for one metabolite."""
    evidence: dict[str, set[str]] = {
        "static_corr": set(),
        "lag_corr": set(),
        "lag_mi": set(),
        "salt_response": set(),
        "known_gene": set(),
    }
    gene_names = [str(gene) for gene in gene_mean.columns]

    static_values = _abs_corr_vector(
        gene_mean.to_numpy(dtype=float),
        metab_mean[metabolite].to_numpy(dtype=float),
    )
    static_scores = {gene: float(score) for gene, score in zip(gene_names, static_values)}
    evidence["static_corr"] = _top_from_scores(static_scores, candidate_top_corr)

    lag_score_by_gene = {gene: 0.0 for gene in gene_names}
    mi_score_by_gene = {gene: 0.0 for gene in gene_names}
    for lag in range(1, int(max_lag) + 1):
        X_lag, y_lag = _lagged_matrix_for_metabolite(gene_mean, metab_delta, metabolite, lag)
        if X_lag.shape[0] == 0:
            continue
        corr_values = _abs_corr_vector(X_lag, y_lag)
        lag_scores = {gene: float(score) for gene, score in zip(gene_names, corr_values)}
        evidence["lag_corr"].update(_top_from_scores(lag_scores, candidate_top_lag))
        for gene, score in lag_scores.items():
            lag_score_by_gene[gene] = max(lag_score_by_gene[gene], float(score))

        try:
            mi_scores = mutual_info_regression(X_lag, y_lag, random_state=0)
        except Exception:
            mi_scores = np.zeros(len(gene_names), dtype=float)
        mi_scores_this_lag = {gene: float(score) for gene, score in zip(gene_names, mi_scores)}
        evidence["lag_mi"].update(_top_from_scores(mi_scores_this_lag, candidate_top_mi))
        for gene, score in mi_scores_this_lag.items():
            mi_score_by_gene[gene] = max(mi_score_by_gene[gene], float(score))

    salt_scores = _salt_response_scores(gene_mean, metab_delta, metabolite)
    evidence["salt_response"] = _top_from_scores(salt_scores, candidate_top_lag)
    known_set = set(str(gene) for gene in known_genes)
    evidence["known_gene"] = set(gene_names).intersection(known_set)

    all_candidates = sorted(
        evidence["static_corr"]
        | evidence["lag_corr"]
        | evidence["lag_mi"]
        | evidence["salt_response"]
    )
    records = []
    for gene in all_candidates:
        flags = {name: int(gene in genes) for name, genes in evidence.items()}
        screen_support_count = (
            flags["static_corr"]
            + flags["lag_corr"]
            + flags["lag_mi"]
            + flags["salt_response"]
        )
        records.append(
            {
                "Gene": gene,
                "StaticCorrScore": float(static_scores.get(gene, 0.0)),
                "LagCorrScore": float(lag_score_by_gene.get(gene, 0.0)),
                "LagMIScore": float(mi_score_by_gene.get(gene, 0.0)),
                "SaltResponseScore": float(salt_scores.get(gene, 0.0)),
                "In_StaticCorr": flags["static_corr"],
                "In_LagCorr": flags["lag_corr"],
                "In_LagMI": flags["lag_mi"],
                "In_SaltResponse": flags["salt_response"],
                "KnownSaltGene": flags["known_gene"],
                "ScreenSupportCount": int(screen_support_count),
            }
        )
    return _limit_candidate_table(pd.DataFrame.from_records(records), max_candidate_genes)


def _lag_confidences(edge_df: pd.DataFrame) -> pd.Series:
    scores = edge_df["RawLagScore"].abs().clip(lower=0.0)
    denom = float(scores.sum()) + 1e-8
    return (scores / denom).clip(0.0, 1.0)


def _bootstrap_stability_for_pair(
    lagged_by_lag: dict[int, pd.DataFrame],
    base_scores_by_lag: dict[int, float],
    *,
    B: int,
    random_state: int,
) -> dict[int, float]:
    if B <= 0:
        best_lag = max(base_scores_by_lag, key=base_scores_by_lag.get)
        return {lag: float(lag == best_lag) for lag in base_scores_by_lag}

    rng = np.random.default_rng(int(random_state))
    selected_counts = {lag: 0 for lag in base_scores_by_lag}
    lags = sorted(base_scores_by_lag)
    for _ in range(int(B)):
        boot_scores: dict[int, float] = {}
        for lag in lags:
            df = lagged_by_lag[lag]
            sampled_parts = []
            for _environment, env_df in df.groupby("environment", sort=False):
                if env_df.empty:
                    continue
                positions = rng.integers(0, len(env_df), size=len(env_df))
                sampled_parts.append(env_df.iloc[positions])
            sample_df = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else df
            boot_scores[lag] = _safe_abs_corr(
                sample_df["x_lag"].to_numpy(dtype=float),
                sample_df["y_delta"].to_numpy(dtype=float),
            )
        best_lag = max(boot_scores, key=boot_scores.get)
        selected_counts[best_lag] += 1
    return {lag: count / float(B) for lag, count in selected_counts.items()}


def _bootstrap_stability_matrix(
    lag_data_by_lag: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    B: int,
    random_state: int,
    n_genes: int,
) -> dict[int, np.ndarray]:
    lags = sorted(lag_data_by_lag)
    if not lags:
        return {}
    if B <= 0:
        base = np.vstack([_abs_corr_vector(X, y) for X, y, _env in (lag_data_by_lag[lag] for lag in lags)])
        winners = np.argmax(base, axis=0)
        return {lag: (winners == idx).astype(float) for idx, lag in enumerate(lags)}

    rng = np.random.default_rng(int(random_state))
    counts = {lag: np.zeros(n_genes, dtype=float) for lag in lags}
    for _ in range(int(B)):
        boot_scores = []
        for lag in lags:
            X, y, env = lag_data_by_lag[lag]
            sampled_indices: list[np.ndarray] = []
            for environment in np.unique(env):
                env_idx = np.where(env == environment)[0]
                if env_idx.size:
                    sampled_indices.append(rng.choice(env_idx, size=env_idx.size, replace=True))
            if sampled_indices:
                idx = np.concatenate(sampled_indices)
                boot_scores.append(_abs_corr_vector(X[idx], y[idx]))
            else:
                boot_scores.append(np.zeros(n_genes, dtype=float))
        winners = np.argmax(np.vstack(boot_scores), axis=0)
        for idx, lag in enumerate(lags):
            counts[lag] += winners == idx
    return {lag: value / float(B) for lag, value in counts.items()}


def _estimate_theta_vector(
    X_tilde: np.ndarray,
    y_tilde: np.ndarray,
    weights: np.ndarray,
    ridge_lambda: float,
) -> np.ndarray:
    X_arr = np.asarray(X_tilde, dtype=float)
    y_arr = np.asarray(y_tilde, dtype=float).reshape(-1)
    w_arr = np.asarray(weights, dtype=float).reshape(-1)
    if X_arr.ndim != 2 or X_arr.shape[0] != y_arr.shape[0] or X_arr.shape[0] != w_arr.shape[0]:
        raise ValueError("X_tilde, y_tilde, and weights have incompatible shapes.")

    valid = np.isfinite(X_arr) & np.isfinite(y_arr[:, None]) & np.isfinite(w_arr[:, None]) & (w_arr[:, None] > 0)
    weighted_xy = np.where(valid, w_arr[:, None] * X_arr * y_arr[:, None], 0.0)
    weighted_xx = np.where(valid, w_arr[:, None] * X_arr * X_arr, 0.0)
    numerator = weighted_xy.sum(axis=0)
    denominator = weighted_xx.sum(axis=0) + float(ridge_lambda)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator > 0)


def _summaries(
    all_edges: pd.DataFrame,
    causal_network: pd.DataFrame,
    known_genes: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if all_edges.empty:
        empty_metab = pd.DataFrame(columns=["Metabolite", "CandidateGenes", "CandidateEdges", "CausalEdges", "TopGene", "TopEdgeScore"])
        empty_gene = pd.DataFrame(columns=["Gene", "CandidateMetaboliteCount", "CausalMetaboliteCount", "KnownSaltGene", "BestEdgeScore"])
        empty_env = pd.DataFrame(columns=["EnvType", "CandidateEdges", "CausalEdges", "MeanEdgeScore"])
        empty_known = pd.DataFrame(columns=["KnownGeneCount", "KnownGenesInCandidates", "KnownGenesInCausalNetwork", "CandidateHitRate", "CausalHitRate"])
        return empty_metab, empty_gene, empty_env, empty_known

    top_edges = all_edges.sort_values(["Metabolite", "EdgeScore"], ascending=[True, False], kind="mergesort")
    top_by_metab = top_edges.drop_duplicates("Metabolite").set_index("Metabolite")
    metab_index = pd.Index(sorted(all_edges["Metabolite"].astype(str).unique()), name="Metabolite")
    metabolite_summary = pd.DataFrame(index=metab_index)
    metabolite_summary["CandidateGenes"] = all_edges.groupby("Metabolite")["Gene"].nunique().reindex(metab_index).fillna(0).astype(int)
    metabolite_summary["CandidateEdges"] = all_edges.groupby("Metabolite").size().reindex(metab_index).fillna(0).astype(int)
    metabolite_summary["CausalEdges"] = causal_network.groupby("Metabolite").size().reindex(metab_index).fillna(0).astype(int) if not causal_network.empty else 0
    metabolite_summary["TopGene"] = top_by_metab["Gene"].reindex(metab_index).fillna("")
    metabolite_summary["TopEdgeScore"] = top_by_metab["EdgeScore"].reindex(metab_index).fillna(np.nan)
    metabolite_summary = metabolite_summary.reset_index()

    gene_index = pd.Index(sorted(all_edges["Gene"].astype(str).unique()), name="Gene")
    gene_summary = pd.DataFrame(index=gene_index)
    gene_summary["CandidateMetaboliteCount"] = all_edges.groupby("Gene")["Metabolite"].nunique().reindex(gene_index).fillna(0).astype(int)
    gene_summary["CausalMetaboliteCount"] = causal_network.groupby("Gene")["Metabolite"].nunique().reindex(gene_index).fillna(0).astype(int) if not causal_network.empty else 0
    gene_summary["KnownSaltGene"] = gene_summary.index.astype(str).isin(known_genes).astype(int)
    gene_summary["BestEdgeScore"] = all_edges.groupby("Gene")["EdgeScore"].max().reindex(gene_index).fillna(np.nan)
    gene_summary = gene_summary.reset_index().sort_values(["CausalMetaboliteCount", "BestEdgeScore"], ascending=[False, False], kind="mergesort")

    env_summary = (
        all_edges.groupby("EnvType", sort=False)
        .agg(CandidateEdges=("Gene", "size"), MeanEdgeScore=("EdgeScore", "mean"))
        .reset_index()
    )
    causal_counts = causal_network.groupby("EnvType").size() if not causal_network.empty else pd.Series(dtype=int)
    env_summary["CausalEdges"] = env_summary["EnvType"].map(causal_counts).fillna(0).astype(int)
    env_summary = env_summary.loc[:, ["EnvType", "CandidateEdges", "CausalEdges", "MeanEdgeScore"]]

    candidate_known = set(all_edges.loc[all_edges["KnownSaltGene"] == 1, "Gene"].astype(str))
    causal_known = set(causal_network.loc[causal_network["KnownSaltGene"] == 1, "Gene"].astype(str)) if not causal_network.empty else set()
    known_count = len(known_genes)
    known_validation = pd.DataFrame(
        [
            {
                "KnownGeneCount": known_count,
                "KnownGenesInCandidates": len(candidate_known),
                "KnownGenesInCausalNetwork": len(causal_known),
                "CandidateHitRate": len(candidate_known) / known_count if known_count else np.nan,
                "CausalHitRate": len(causal_known) / known_count if known_count else np.nan,
            }
        ]
    )
    return metabolite_summary, gene_summary, env_summary, known_validation


def run_loenet(adata: ad.AnnData, config, known_genes: Iterable[str] = ()) -> dict[str, object]:
    """Run LOENet on a preprocessed AnnData object."""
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
    metabolite_names = [str(name) for name in metab_mean.columns]
    logger.info("Running LOENet on %d metabolites.", len(metabolite_names))

    for metab_idx, metabolite in enumerate(metabolite_names):
        metab_start = perf_counter()
        candidates = select_candidate_genes(
            gene_mean,
            metab_mean,
            metab_delta,
            metabolite,
            max_lag=int(config.max_lag),
            candidate_top_corr=int(config.candidate_top_corr),
            candidate_top_lag=int(config.candidate_top_lag),
            candidate_top_mi=int(config.candidate_top_mi),
            max_candidate_genes=int(config.max_candidate_genes),
            known_genes=known_set,
        )
        if candidates.empty:
            logger.info(
                "LOENet metabolite %d/%d %s: no candidates (%.2fs).",
                metab_idx + 1,
                len(metabolite_names),
                metabolite,
                perf_counter() - metab_start,
            )
            continue

        candidate_genes = candidates["Gene"].astype(str).tolist()
        candidate_info = candidates.set_index("Gene", drop=False)
        n_candidates = len(candidate_genes)
        logger.info(
            "LOENet metabolite %d/%d %s: %d candidate genes.",
            metab_idx + 1,
            len(metabolite_names),
            metabolite,
            n_candidates,
        )

        lag_rows_for_metabolite: list[dict[str, object]] = []
        lag_raw_scores: dict[int, np.ndarray] = {}
        lag_data_for_bootstrap: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        lag_effect_rows: dict[int, list[dict[str, object]]] = {}

        for lag in range(1, int(config.max_lag) + 1):
            sample_df, X_lag = _lagged_design_for_candidates(
                gene_mean,
                metab_mean,
                metab_delta,
                metab_weight,
                metabolite,
                candidate_genes,
                lag,
            )
            if sample_df.empty or sample_df["environment"].nunique() < 2 or len(sample_df) < 6:
                continue

            confounders = causal.build_confounder_matrix(sample_df, pc_df)
            weights = sample_df["weight"].to_numpy(dtype=float)
            y_tilde, X_tilde = causal.residualize_matrix_crossfit(
                sample_df["y_delta"].to_numpy(dtype=float),
                X_lag,
                confounders,
                sample_df["environment"].to_numpy(dtype=str),
                weights=weights,
                model_type=config.orthogonal_model,
            )
            theta_all = _estimate_theta_vector(
                X_tilde,
                y_tilde,
                weights,
                ridge_lambda=float(config.theta_ridge_lambda),
            )

            env_values = sample_df["environment"].astype(str).to_numpy()
            theta_by_env_arrays: dict[str, np.ndarray] = {}
            for environment in ["HS", "HC", "JS", "JC"]:
                mask = env_values == environment
                if np.any(mask):
                    theta_by_env_arrays[environment] = _estimate_theta_vector(
                        X_tilde[mask],
                        y_tilde[mask],
                        weights[mask],
                        ridge_lambda=float(config.theta_ridge_lambda),
                    )
                else:
                    theta_by_env_arrays[environment] = np.zeros(n_candidates, dtype=float)

            rows_this_lag: list[dict[str, object]] = []
            raw_scores = np.zeros(n_candidates, dtype=float)
            for gene_idx, gene in enumerate(candidate_genes):
                theta_env = {
                    environment: float(theta_by_env_arrays[environment][gene_idx])
                    for environment in ["HS", "HC", "JS", "JC"]
                }
                env_type, env_score, _env_scores = assign_env_type(theta_env)
                theta = float(theta_all[gene_idx])
                raw_scores[gene_idx] = abs(theta) * float(env_score)
                info = candidate_info.loc[gene]
                rows_this_lag.append(
                    {
                        "Gene": gene,
                        "Metabolite": metabolite,
                        "Direction": f"{gene}(t-{lag}) -> {metabolite}(t)",
                        "BestLag": int(lag),
                        "Theta": theta,
                        "Sign": "positive" if theta >= 0 else "negative",
                        "EnvType": str(env_type),
                        "EnvScore": float(np.clip(env_score, 0.0, 1.0)),
                        "Theta_HS": theta_env["HS"],
                        "Theta_HC": theta_env["HC"],
                        "Theta_JS": theta_env["JS"],
                        "Theta_JC": theta_env["JC"],
                        "ScreenSupportCount": int(info.ScreenSupportCount),
                        "KnownSaltGene": int(info.KnownSaltGene),
                        "StaticCorrScore": float(info.StaticCorrScore),
                        "LagCorrScore": float(info.LagCorrScore),
                        "LagMIScore": float(info.LagMIScore),
                        "SaltResponseScore": float(info.SaltResponseScore),
                    }
                )

            lag_effect_rows[lag] = rows_this_lag
            lag_raw_scores[lag] = raw_scores
            lag_data_for_bootstrap[lag] = (
                X_lag,
                sample_df["y_delta"].to_numpy(dtype=float),
                sample_df["environment"].astype(str).to_numpy(),
            )

        if not lag_effect_rows:
            logger.info(
                "LOENet metabolite %d/%d %s: no valid lagged samples after candidate screening (%.2fs).",
                metab_idx + 1,
                len(metabolite_names),
                metabolite,
                perf_counter() - metab_start,
            )
            continue

        stabilities = _bootstrap_stability_matrix(
            lag_data_for_bootstrap,
            B=int(config.bootstrap),
            random_state=int(config.random_state) + metab_idx,
            n_genes=n_candidates,
        )
        raw_score_matrix = np.vstack([lag_raw_scores[lag] for lag in sorted(lag_raw_scores)])
        raw_score_sum = raw_score_matrix.sum(axis=0) + 1e-8
        lag_confidences = {
            lag: (lag_raw_scores[lag] / raw_score_sum).clip(0.0, 1.0)
            for lag in lag_raw_scores
        }

        gene_position = {gene: idx for idx, gene in enumerate(candidate_genes)}
        for lag, rows_this_lag in lag_effect_rows.items():
            for row in rows_this_lag:
                gene_idx = gene_position[str(row["Gene"])]
                row["Stability"] = float(np.clip(stabilities.get(lag, np.zeros(n_candidates))[gene_idx], 0.0, 1.0))
                row["LagConfidence"] = float(np.clip(lag_confidences[lag][gene_idx], 0.0, 1.0))
                lag_rows_for_metabolite.append(row)

        metab_edges = pd.DataFrame(lag_rows_for_metabolite)
        theta_abs = metab_edges["Theta"].abs()
        max_theta = float(theta_abs.max())
        metab_edges["NormTheta"] = theta_abs / max_theta if max_theta > 0 else 0.0
        metab_edges["EdgeScore"] = (
            0.40 * metab_edges["NormTheta"].astype(float)
            + 0.25 * metab_edges["Stability"].astype(float)
            + 0.20 * metab_edges["EnvScore"].astype(float)
            + 0.15 * metab_edges["LagConfidence"].astype(float)
        ).clip(0.0, 1.0)
        best_edges = (
            metab_edges.sort_values(["Gene", "EdgeScore", "BestLag"], ascending=[True, False, True], kind="mergesort")
            .drop_duplicates("Gene", keep="first")
        )
        all_edge_rows.extend(best_edges.to_dict(orient="records"))
        logger.info(
            "LOENet metabolite %d/%d %s: selected %d best candidate edges in %.2fs.",
            metab_idx + 1,
            len(metabolite_names),
            metabolite,
            len(best_edges),
            perf_counter() - metab_start,
        )

    all_edges = pd.DataFrame(all_edge_rows)
    if not all_edges.empty:
        all_edges = all_edges.sort_values(["Metabolite", "EdgeScore", "Gene"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)
    else:
        all_edges = pd.DataFrame(
            columns=[
                "Gene", "Metabolite", "Direction", "BestLag", "Theta", "Sign", "EnvType", "EnvScore",
                "Theta_HS", "Theta_HC", "Theta_JS", "Theta_JC", "Stability", "LagConfidence",
                "ScreenSupportCount", "KnownSaltGene", "EdgeScore",
            ]
        )

    causal_network = all_edges.loc[
        (all_edges["Stability"].astype(float) >= float(config.min_stability))
        & (all_edges["EdgeScore"].astype(float) >= float(config.min_edge_score))
    ].copy()
    causal_network = causal_network.sort_values(["Metabolite", "EdgeScore", "Gene"], ascending=[True, False, True], kind="mergesort").reset_index(drop=True)

    metabolite_summary, gene_summary, env_summary, known_validation = _summaries(
        all_edges,
        causal_network,
        known_set,
    )
    metadata = {
        "algorithm": "LOENet",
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
    }
    return {
        "metabolite_summary": metabolite_summary,
        "causal_network": causal_network,
        "all_edges": all_edges,
        "gene_summary": gene_summary,
        "env_summary": env_summary,
        "known_gene_validation": known_validation,
        "metadata": metadata,
    }


__all__ = ["load_known_genes", "run_loenet", "select_candidate_genes"]
