from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple

from .utils import safe_mkdir

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass
class AnalysisConfig:
    """Configuration container for the AOI-Net causal workflow."""

    # -- Project ------------------------------------------------------------------
    output_dir: str = "results"
    group_table_path: str | None = None
    random_state: int = 42

    # -- Preprocessing -------------------------------------------------------------
    missing_feature_threshold: float = 0.5
    knn_neighbors: int = 5
    trans_log2: bool = False
    metab_log2: bool = True

    # -- AOI-Net --------------------------------------------------------------------
    max_lag: int = 3
    n_pcs: int = 2
    prescreen_top_k: int = 500
    orthogonal_model: str = "ridge"
    crossfit: str = "leave-one-environment-out"
    gamma_grid: Tuple[float, ...] = field(default_factory=lambda: (1.0, 2.0, 4.0, 8.0, 16.0))
    target_q: int = 10
    target_pfer: float = 1.0
    pi_threshold: float | None = None
    cpss_repeats: int = 50
    lambda_grid_size: int = 24
    group_lasso_max_iter: int = 1000
    group_lasso_tol: float = 1e-5
    gene_score_support_weight: float = 0.5
    known_salt_gene_file: str | None = None
    reliability_weight_epsilon: float = 1e-6

    # -- Runtime ------------------------------------------------------------------
    n_threads: int = -1
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        self.output_dir = str(self.output_dir)
        self.group_table_path = (
            None if self.group_table_path is None else str(self.group_table_path).strip() or None
        )
        self.log_level = str(self.log_level).upper().strip()

        if self.group_table_path is None:
            raise ValueError(
                "group_table_path is required and must point to a group table with "
                "sample_id, group1, and group2 columns."
            )
        if self.log_level not in _VALID_LOG_LEVELS:
            raise ValueError(f"log_level must be one of: {sorted(_VALID_LOG_LEVELS)}.")
        if not (0 <= self.missing_feature_threshold < 1):
            raise ValueError("missing_feature_threshold must be within [0, 1).")
        if self.knn_neighbors < 1:
            raise ValueError("knn_neighbors must be at least 1.")
        if self.max_lag < 1:
            raise ValueError("max_lag must be at least 1.")
        if self.n_pcs < 0:
            raise ValueError("n_pcs must be non-negative.")
        if self.prescreen_top_k < 1:
            raise ValueError("prescreen_top_k must be at least 1.")
        self.orthogonal_model = str(self.orthogonal_model).lower().strip()
        if self.orthogonal_model != "ridge":
            raise ValueError("orthogonal_model currently supports only 'ridge'.")
        self.crossfit = str(self.crossfit).lower().strip()
        if self.crossfit != "leave-one-environment-out":
            raise ValueError("crossfit currently supports only 'leave-one-environment-out'.")
        gamma_grid = tuple(sorted({float(value) for value in self.gamma_grid if float(value) >= 1.0}))
        if not gamma_grid:
            raise ValueError("gamma_grid must contain at least one value >= 1.")
        self.gamma_grid = gamma_grid
        if self.target_q < 1:
            raise ValueError("target_q must be at least 1.")
        if self.target_pfer <= 0:
            raise ValueError("target_pfer must be positive.")
        if self.pi_threshold is not None and not (0.5 < float(self.pi_threshold) < 1.0):
            raise ValueError("pi_threshold must be within (0.5, 1.0) when provided.")
        if self.cpss_repeats < 1:
            raise ValueError("cpss_repeats must be at least 1.")
        if self.lambda_grid_size < 3:
            raise ValueError("lambda_grid_size must be at least 3.")
        if self.group_lasso_max_iter < 10:
            raise ValueError("group_lasso_max_iter must be at least 10.")
        if self.group_lasso_tol <= 0:
            raise ValueError("group_lasso_tol must be positive.")
        if self.gene_score_support_weight < 0:
            raise ValueError("gene_score_support_weight must be non-negative.")
        if self.reliability_weight_epsilon <= 0:
            raise ValueError("reliability_weight_epsilon must be positive.")
        self.known_salt_gene_file = (
            None if self.known_salt_gene_file is None else str(self.known_salt_gene_file).strip() or None
        )
        safe_mkdir(self.output_dir)

    def resolved_threads(self) -> int:
        if self.n_threads == -1:
            return max(1, os.cpu_count() or 1)
        return max(1, int(self.n_threads))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
