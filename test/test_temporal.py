import numpy as np
import pandas as pd

from omicsprism.temporal import aggregate_replicates_with_variance, build_lagged_samples, compute_delta_y


def _toy_inputs():
    index = ["HS01_R1", "HS01_R2", "HS02_R1", "HS02_R2", "HC01_R1", "HC01_R2"]
    gene_df = pd.DataFrame({"Gene_1": [1, 3, 5, 7, 10, 12]}, index=index, dtype=float)
    metab_df = pd.DataFrame({"Metab_1": [2, 4, 8, 10, 20, 24]}, index=index, dtype=float)
    meta_df = pd.DataFrame(
        {
            "environment": ["HS", "HS", "HS", "HS", "HC", "HC"],
            "variety": ["H", "H", "H", "H", "H", "H"],
            "treatment": ["S", "S", "S", "S", "C", "C"],
            "time": [1, 1, 2, 2, 1, 1],
        },
        index=index,
    )
    return gene_df, metab_df, meta_df


def test_aggregate_replicates_with_variance_does_not_cross_time():
    gene_df, metab_df, meta_df = _toy_inputs()
    gene_mean, metab_mean, _gene_var, metab_var, metab_weight = aggregate_replicates_with_variance(
        gene_df,
        metab_df,
        meta_df,
    )

    assert gene_mean.loc[("HS", 1), "Gene_1"] == 2
    assert gene_mean.loc[("HS", 2), "Gene_1"] == 6
    assert metab_mean.loc[("HS", 1), "Metab_1"] == 3
    assert metab_var.loc[("HS", 1), "Metab_1"] == 2
    assert np.isfinite(metab_weight.loc[("HS", 1), "Metab_1"])


def test_lag_alignment_uses_gene_previous_time_for_delta_y():
    gene_df, metab_df, meta_df = _toy_inputs()
    gene_mean, metab_mean, _gene_var, _metab_var, metab_weight = aggregate_replicates_with_variance(
        gene_df,
        metab_df,
        meta_df,
    )
    delta = compute_delta_y(metab_mean)
    lagged = build_lagged_samples(gene_mean, metab_mean, delta, metab_weight, "Metab_1", "Gene_1", lag=1)

    row = lagged.loc[lagged["environment"].eq("HS")].iloc[0]
    assert row["time"] == 2
    assert row["x_lag"] == 2
    assert row["y_delta"] == 6
