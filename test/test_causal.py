import numpy as np
import pandas as pd

from omicsprism.causal import estimate_edge_effect, estimate_theta


def test_estimate_theta_recovers_linear_effect():
    x = np.arange(1, 11, dtype=float)
    y = 2.0 * x
    theta = estimate_theta(x, y, ridge_lambda=0.0)
    assert theta == 2.0


def test_estimate_edge_effect_returns_positive_theta_on_linear_data():
    rows = []
    for env in ["HS", "HC", "JS", "JC"]:
        for time in range(2, 8):
            x = float(time)
            rows.append(
                {
                    "environment": env,
                    "variety": env[0],
                    "treatment": env[1],
                    "time": time,
                    "x_lag": x,
                    "y_delta": 1.5 * x,
                    "y_lag1": 0.0,
                    "weight": 1.0,
                }
            )
    lagged = pd.DataFrame(rows)
    confounders = pd.DataFrame(
        {
            "variety_H": lagged["variety"].eq("H").astype(float),
            "treatment_S": lagged["treatment"].eq("S").astype(float),
            "time": 0.0,
            "time2": 0.0,
            "y_lag1": 0.0,
        }
    )
    result = estimate_edge_effect(lagged, confounders)
    assert result["theta_all"] > 1.0
    assert result["sign"] == "positive"
