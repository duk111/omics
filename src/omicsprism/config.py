from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import Dict, Tuple

from .utils import safe_mkdir

_VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


@dataclass
class AnalysisConfig:
    """Configuration container for the FAITH-Net association workflow."""

    # -- Project ------------------------------------------------------------------
    output_dir: str = "results"
    group_table_path: str | None = None
    random_state: int = 42

    # -- Preprocessing -------------------------------------------------------------
    missing_feature_threshold: float = 0.5
    knn_neighbors: int = 5
    trans_log2: bool = False
    metab_log2: bool = False

    # -- Screening ------------------------------------------------------------------
    screen_top_k_per_method: int = 1000
    fdr_alpha: float = 0.05

    # -- FAITH-Net -------------------------------------------------------------------
    max_lag: int = 3
    use_delta_y: bool = True
    n_pcs: int = 2
    candidate_top_corr: int = 300
    candidate_top_lag: int = 200
    candidate_top_mi: int = 300
    max_candidate_genes: int = 300
    orthogonal_model: str = "ridge"
    crossfit: str = "leave-one-environment-out"
    bootstrap: int = 100
    min_stability: float = 0.30
    min_edge_score: float = 0.60
    known_salt_gene_file: str | None = None
    theta_ridge_lambda: float = 1e-6
    reliability_weight_epsilon: float = 1e-6
    faith_gamma_v_grid: Tuple[float, ...] = field(default_factory=lambda: (1.0, 2.0, 4.0, 8.0, 16.0))
    faith_gamma_t: float = 1.0
    faith_q: int = 50
    faith_lambda_path_min_q: int = 5
    faith_lambda_path_max_q: int = 80
    faith_rho2: float = 0.5
    faith_rho3: float = 0.2
    faith_pi_thr: float = 0.75
    faith_fista_max_iter: int = 300
    faith_fista_tol: float = 1e-4
    faith_lambda_path_size: int = 18
    faith_min_metabolite_support: int = 2

    # -- XGBoost --------------------------------------------------------------------
    xgb_n_estimators: int = 200
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.10
    xgb_subsample: float = 0.80
    xgb_colsample_bytree: float = 0.80

    # -- ElasticNet ----------------------------------------------------------------
    elastic_net_alpha_search: bool = True
    elastic_net_fixed_alpha: float = 0.01
    elastic_net_l1_ratio: float = 0.50
    elastic_net_l1_ratio_grid: Tuple[float, ...] = field(
        default_factory=lambda: (0.10, 0.30, 0.50, 0.70, 0.90, 0.95, 0.99)
    )
    elastic_net_max_iter: int = 20000

    # -- Model selection ----------------------------------------------------------
    selection_ratio: float = 0.20
    min_features: int = 10
    max_features: int = 50

    # -- Runtime ------------------------------------------------------------------
    n_threads: int = -1
    cv_folds: int = 5
    export_audit_tables: bool = False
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
        if self.screen_top_k_per_method < 1:
            raise ValueError("screen_top_k_per_method must be at least 1.")
        if not (0 <= self.missing_feature_threshold < 1):
            raise ValueError("missing_feature_threshold must be within [0, 1).")
        if self.knn_neighbors < 1:
            raise ValueError("knn_neighbors must be at least 1.")
        if not (0 < self.fdr_alpha <= 1):
            raise ValueError("fdr_alpha must be within (0, 1].")
        if not (0 < self.selection_ratio <= 1):
            raise ValueError("selection_ratio must be within (0, 1].")
        if self.max_lag < 1:
            raise ValueError("max_lag must be at least 1.")
        if self.n_pcs < 0:
            raise ValueError("n_pcs must be non-negative.")
        if self.candidate_top_corr < 1 or self.candidate_top_lag < 1 or self.candidate_top_mi < 1:
            raise ValueError("candidate top-k parameters must be at least 1.")
        if self.max_candidate_genes < 1:
            raise ValueError("max_candidate_genes must be at least 1.")
        self.orthogonal_model = str(self.orthogonal_model).lower().strip()
        if self.orthogonal_model != "ridge":
            raise ValueError("orthogonal_model currently supports only 'ridge'.")
        self.crossfit = str(self.crossfit).lower().strip()
        if self.crossfit != "leave-one-environment-out":
            raise ValueError("crossfit currently supports only 'leave-one-environment-out'.")
        if self.bootstrap < 0:
            raise ValueError("bootstrap must be non-negative.")
        if not (0 <= self.min_stability <= 1):
            raise ValueError("min_stability must be within [0, 1].")
        if not (0 <= self.min_edge_score <= 1):
            raise ValueError("min_edge_score must be within [0, 1].")
        if self.theta_ridge_lambda < 0:
            raise ValueError("theta_ridge_lambda must be non-negative.")
        if self.reliability_weight_epsilon <= 0:
            raise ValueError("reliability_weight_epsilon must be positive.")
        cleaned_gamma_grid = sorted({float(value) for value in self.faith_gamma_v_grid if float(value) >= 1.0})
        if not cleaned_gamma_grid:
            raise ValueError("faith_gamma_v_grid must contain at least one value >= 1.")
        self.faith_gamma_v_grid = tuple(cleaned_gamma_grid)
        if self.faith_gamma_t < 1.0:
            raise ValueError("faith_gamma_t must be at least 1.")
        if self.faith_q < 1:
            raise ValueError("faith_q must be at least 1.")
        if self.faith_lambda_path_min_q < 1 or self.faith_lambda_path_max_q < 1:
            raise ValueError("faith lambda path q bounds must be positive.")
        if self.faith_lambda_path_min_q > self.faith_lambda_path_max_q:
            raise ValueError("faith_lambda_path_min_q cannot exceed faith_lambda_path_max_q.")
        if self.faith_rho2 < 0 or self.faith_rho3 < 0:
            raise ValueError("faith_rho2 and faith_rho3 must be non-negative.")
        if not (0.5 < self.faith_pi_thr < 1.0):
            raise ValueError("faith_pi_thr must be within (0.5, 1).")
        if self.faith_fista_max_iter < 1:
            raise ValueError("faith_fista_max_iter must be positive.")
        if self.faith_fista_tol <= 0:
            raise ValueError("faith_fista_tol must be positive.")
        if self.faith_lambda_path_size < 3:
            raise ValueError("faith_lambda_path_size must be at least 3.")
        if self.faith_min_metabolite_support < 1:
            raise ValueError("faith_min_metabolite_support must be at least 1.")
        self.known_salt_gene_file = (
            None if self.known_salt_gene_file is None else str(self.known_salt_gene_file).strip() or None
        )
        if self.min_features <= 0 or self.max_features <= 0:
            raise ValueError("min_features and max_features must be positive.")
        if self.min_features > self.max_features:
            raise ValueError("min_features cannot be larger than max_features.")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2.")
        if self.elastic_net_fixed_alpha <= 0:
            raise ValueError("elastic_net_fixed_alpha must be positive.")
        if not (0 < self.elastic_net_l1_ratio <= 1):
            raise ValueError("elastic_net_l1_ratio must be within (0, 1].")
        if self.elastic_net_max_iter < 1000:
            raise ValueError("elastic_net_max_iter must be at least 1000.")
        if not self.elastic_net_l1_ratio_grid:
            raise ValueError("elastic_net_l1_ratio_grid must not be empty.")
        if self.xgb_n_estimators < 1:
            raise ValueError("xgb_n_estimators must be at least 1.")
        if self.xgb_max_depth < 1:
            raise ValueError("xgb_max_depth must be at least 1.")
        if self.xgb_learning_rate <= 0:
            raise ValueError("xgb_learning_rate must be positive.")
        if not (0 < self.xgb_subsample <= 1):
            raise ValueError("xgb_subsample must be within (0, 1].")
        if not (0 < self.xgb_colsample_bytree <= 1):
            raise ValueError("xgb_colsample_bytree must be within (0, 1].")

        cleaned_l1_ratio_grid = sorted(
            {float(value) for value in self.elastic_net_l1_ratio_grid if 0 < float(value) <= 1}
        )
        if not cleaned_l1_ratio_grid:
            raise ValueError("elastic_net_l1_ratio_grid values must be within (0, 1].")
        self.elastic_net_l1_ratio_grid = tuple(cleaned_l1_ratio_grid)

        safe_mkdir(self.output_dir)

    def resolved_threads(self) -> int:
        if self.n_threads == -1:
            return max(1, os.cpu_count() or 1)
        return max(1, int(self.n_threads))

    def target_feature_count(self, n_samples: int, n_features: int) -> int:
        if n_features <= 0:
            return 0
        target_k = max(int(self.min_features), int(n_samples * self.selection_ratio))
        return min(target_k, int(self.max_features), int(n_features))

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)
