import numpy as np
import pandas as pd

from omicsprism.faith import (
    FaithTask,
    _factored_anchor_transform,
    _build_lagged_design,
    _lagged_top3_pearson_mas,
    _global_salt_mas_prescreen,
    _salt_response_top3_strength,
    fit_tree_guided_multitask,
)


def test_factored_anchor_scales_variety_contrast_without_moving_treatment_contrast():
    env = np.array(["HS", "HC", "JS", "JC"], dtype=str)
    values = np.array([1.0, 1.0, -1.0, -1.0])

    transformed = _factored_anchor_transform(values, env, gamma_v=4.0, gamma_t=1.0, gamma_vt=1.0)

    assert np.allclose(transformed, values * 2.0)


def test_tree_guided_multitask_keeps_shared_signal_gene_under_stronger_penalty():
    rng = np.random.default_rng(0)
    n_samples = 40
    n_genes = 4
    n_metabolites = 2
    max_lag = 2
    env = np.array(["HS", "HC", "JS", "JC"] * 10)
    times = np.tile(np.arange(1, 11), 4)[:n_samples]
    sample_df = pd.DataFrame({"environment": env, "time": times})
    tasks = []

    for metabolite_idx in range(n_metabolites):
        x = rng.normal(size=(n_samples, n_genes * max_lag)).astype(np.float32)
        y = x[:, 1 * max_lag + 0] * 1.5 + rng.normal(scale=0.1, size=n_samples)
        tasks.append(
            FaithTask(
                metabolite=f"M{metabolite_idx}",
                sample_df=sample_df,
                y=y.astype(np.float32),
                x=x,
                weights=np.ones(n_samples, dtype=np.float32),
                env=env,
                times=times,
            )
        )

    fit = fit_tree_guided_multitask(
        tasks,
        n_genes,
        n_metabolites,
        max_lag,
        lambda1=1.0,
        rho2=0.5,
        rho3=0.1,
        max_iter=200,
        tol=1e-5,
    )

    assert fit.selected_genes.tolist() == [False, True, False, False]
    assert fit.n_iter > 1


def test_salt_mas_prescreen_uses_top3_salt_strength_without_gds():
    index = pd.MultiIndex.from_product(
        [["HS", "HC", "JS", "JC"],
         [1, 2, 3, 4]],
        names=["environment", "time"],
    )
    gene_mean = pd.DataFrame(
        {
            "g_salt": [
                1.0, 2.0, 3.0, 4.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
            "g_mas": [
                0.0, 1.0, 0.0, -1.0,
                0.0, 1.0, 0.0, -1.0,
                0.0, 1.0, 0.0, -1.0,
                0.0, 1.0, 0.0, -1.0,
            ],
            "g_low": np.zeros(16),
        },
        index=index,
    )
    metab_mean = pd.DataFrame(
        {
            "m1": gene_mean["g_mas"].to_numpy(),
            "m2": -gene_mean["g_mas"].to_numpy(),
        },
        index=index,
    )

    s_salt = _salt_response_top3_strength(gene_mean)
    selected, table = _global_salt_mas_prescreen(gene_mean, metab_mean, top_k=2)

    assert np.isclose(s_salt["g_salt"], 3.0)
    assert selected == ["g_mas", "g_salt"]
    assert "GDS" not in table.columns
    assert "Rank_GDS" not in table.columns
    assert {"S_salt", "MAS", "Rank_S_salt", "Rank_MAS", "Rank_best"}.issubset(table.columns)
    assert table.loc[table["Gene"].eq("g_salt"), "Rank_best"].item() == 1
    assert table.loc[table["Gene"].eq("g_mas"), "Rank_best"].item() == 1


def test_mas_default_includes_lag_2():
    index = pd.MultiIndex.from_product([["HS"], [1, 2, 3, 4, 5, 6]], names=["environment", "time"])
    gene_mean = pd.DataFrame({"g1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}, index=index)
    metab_mean = pd.DataFrame({"m1": [50.0, 50.0, 3.0, 4.0, 5.0, 6.0]}, index=index)

    with_lag_2 = _lagged_top3_pearson_mas(gene_mean, metab_mean)
    without_lag_2 = _lagged_top3_pearson_mas(gene_mean, metab_mean, lags=(0, 1))

    assert with_lag_2["g1"] > without_lag_2["g1"]


def test_lagged_design_targets_metabolite_level_with_lags_0_1_2():
    index = pd.MultiIndex.from_product([["HS"], [1, 2, 3]], names=["environment", "time"])
    gene_mean = pd.DataFrame(
        {
            "g1": [10.0, 20.0, 30.0],
            "g2": [1.0, 2.0, 3.0],
        },
        index=index,
    )
    metab_mean = pd.DataFrame({"m1": [100.0, 120.0, 150.0]}, index=index)
    metab_weight = pd.DataFrame({"m1": [1.0, 2.0, 3.0]}, index=index)

    sample_df, x = _build_lagged_design(
        gene_mean,
        metab_mean,
        metab_weight,
        "m1",
        ["g1", "g2"],
        max_lag=2,
    )

    assert sample_df.shape[0] == 1
    row = sample_df.iloc[0]
    assert row["time"] == 3
    assert row["y_level"] == 150.0
    assert row["y_lag1"] == 120.0
    assert "y_delta" not in sample_df.columns
    assert x.shape == (1, 6)
    assert np.allclose(x[0], [30.0, 3.0, 20.0, 2.0, 10.0, 1.0])
