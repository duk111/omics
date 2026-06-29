from __future__ import annotations

import numpy as np


def assign_env_type(theta_env: dict[str, float]) -> tuple[str, float, dict[str, float]]:
    """Assign LOENet environment type and score from per-environment theta."""
    eps = 1e-8
    values = {env: float(theta_env.get(env, 0.0)) for env in ["HS", "HC", "JS", "JC"]}
    arr = np.asarray(list(values.values()), dtype=float)
    mean_abs = float(abs(np.mean(arr)))
    common = float(np.exp(-np.var(arr) / (mean_abs + eps)))

    salt_num = abs(values["HS"]) + abs(values["JS"])
    salt_den = abs(values["HC"]) + abs(values["JC"]) + eps
    salt_amplification = salt_num / salt_den
    salt_invariance = float(np.exp(-abs(values["HS"] - values["JS"]) / (salt_num + eps)))
    salt_specific = float((salt_amplification / (1.0 + salt_amplification)) * salt_invariance)

    tolerant_ratio = abs(values["HS"]) / (abs(values["JS"]) + abs(values["HC"]) + eps)
    tolerant_specific = float(tolerant_ratio / (1.0 + tolerant_ratio))

    scores = {
        "common_stable": float(np.clip(common, 0.0, 1.0)),
        "salt_specific": float(np.clip(salt_specific, 0.0, 1.0)),
        "tolerant_specific": float(np.clip(tolerant_specific, 0.0, 1.0)),
    }
    env_type = max(scores, key=scores.get)
    return env_type, scores[env_type], scores


__all__ = ["assign_env_type"]
