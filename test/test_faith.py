import numpy as np
import pandas as pd

from omicsprism.faith import (
    FaithTask,
    _factored_anchor_transform,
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
