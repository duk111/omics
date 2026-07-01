from __future__ import annotations

import numpy as np
import pandas as pd


def aggregate_replicates_with_variance(
    gene_df: pd.DataFrame,
    metab_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    eps: float = 1e-6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate biological replicates within the same environment and time.

    Returns gene/metabolite means, replicate variances, and clipped metabolite
    reliability weights. All returned frames share a MultiIndex of
    ``environment, time`` sorted by environment then time.
    """
    required = {"environment", "variety", "treatment", "time"}
    missing = sorted(required.difference(meta_df.columns))
    if missing:
        raise ValueError(f"Missing FAITH-Net sample metadata columns: {missing}")

    meta = meta_df.loc[gene_df.index].copy()
    meta["environment"] = meta["environment"].astype(str)
    meta["variety"] = meta["variety"].astype(str)
    meta["treatment"] = meta["treatment"].astype(str)
    meta["time"] = meta["time"].astype(int)

    group_keys = ["environment", "variety", "treatment", "time"]
    sample_groups = meta.groupby(group_keys, sort=True).groups

    index_tuples: list[tuple[str, int]] = []
    gene_means: list[np.ndarray] = []
    metab_means: list[np.ndarray] = []
    gene_vars: list[np.ndarray] = []
    metab_vars: list[np.ndarray] = []

    for (environment, _variety, _treatment, time), sample_ids in sample_groups.items():
        sample_list = list(sample_ids)
        gene_block = gene_df.loc[sample_list].astype(float)
        metab_block = metab_df.loc[sample_list].astype(float)
        index_tuples.append((str(environment), int(time)))
        gene_means.append(gene_block.mean(axis=0).to_numpy(dtype=np.float32))
        metab_means.append(metab_block.mean(axis=0).to_numpy(dtype=np.float32))
        gene_vars.append(gene_block.var(axis=0, ddof=1).fillna(0.0).to_numpy(dtype=np.float32))
        metab_vars.append(metab_block.var(axis=0, ddof=1).fillna(0.0).to_numpy(dtype=np.float32))

    multi_index = pd.MultiIndex.from_tuples(index_tuples, names=["environment", "time"])
    gene_mean = pd.DataFrame(gene_means, index=multi_index, columns=gene_df.columns).sort_index()
    metab_mean = pd.DataFrame(metab_means, index=multi_index, columns=metab_df.columns).sort_index()
    gene_var = pd.DataFrame(gene_vars, index=multi_index, columns=gene_df.columns).sort_index()
    metab_var = pd.DataFrame(metab_vars, index=multi_index, columns=metab_df.columns).sort_index()

    metab_weight = 1.0 / (metab_var + float(eps))
    if metab_weight.size:
        lower = metab_weight.quantile(0.05, axis=0)
        upper = metab_weight.quantile(0.95, axis=0)
        metab_weight = metab_weight.clip(lower=lower, upper=upper, axis=1)
    metab_weight = metab_weight.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return gene_mean, metab_mean, gene_var, metab_var, metab_weight


def compute_delta_y(metab_mean: pd.DataFrame) -> pd.DataFrame:
    """Compute DeltaY(t) = Y(t) - Y(t-1) within each environment."""
    pieces = []
    for environment, env_df in metab_mean.groupby(level="environment", sort=False):
        env_sorted = env_df.droplevel("environment").sort_index()
        delta = env_sorted.diff().iloc[1:].copy()
        delta.index = pd.MultiIndex.from_product(
            [[environment], delta.index.astype(int)],
            names=["environment", "time"],
        )
        pieces.append(delta)
    if not pieces:
        return pd.DataFrame(columns=metab_mean.columns)
    return pd.concat(pieces).sort_index()


def build_lagged_samples(
    gene_mean: pd.DataFrame,
    metab_mean: pd.DataFrame,
    metab_delta: pd.DataFrame,
    metab_weight: pd.DataFrame,
    metabolite: str,
    gene: str,
    lag: int,
) -> pd.DataFrame:
    """Build aligned samples for Gene(t-lag) -> DeltaMetabolite(t)."""
    rows: list[dict[str, object]] = []
    lag = int(lag)
    for environment, delta_env in metab_delta.groupby(level="environment", sort=False):
        times = delta_env.droplevel("environment").index.astype(int).tolist()
        variety = str(environment)[0]
        treatment = str(environment)[1] if len(str(environment)) > 1 else ""
        for time in times:
            y_key = (environment, int(time))
            x_key = (environment, int(time) - lag)
            y_lag_key = (environment, int(time) - 1)
            if x_key not in gene_mean.index or y_lag_key not in metab_mean.index:
                continue
            rows.append(
                {
                    "environment": str(environment),
                    "variety": variety,
                    "treatment": treatment,
                    "time": int(time),
                    "lag": lag,
                    "gene": str(gene),
                    "metabolite": str(metabolite),
                    "x_lag": float(gene_mean.loc[x_key, gene]),
                    "y_delta": float(metab_delta.loc[y_key, metabolite]),
                    "y_lag1": float(metab_mean.loc[y_lag_key, metabolite]),
                    "weight": float(metab_weight.loc[y_key, metabolite]) if y_key in metab_weight.index else 1.0,
                }
            )
    return pd.DataFrame(rows)


__all__ = [
    "aggregate_replicates_with_variance",
    "build_lagged_samples",
    "compute_delta_y",
]
