#!/usr/bin/env python3
"""Command-line entry point for the OmicsPrism AOI-Net pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omicsprism import AnalysisConfig, MultiOmicsEngine, load_as_anndata, preprocess_adata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OmicsPrism AOI-Net gene-metabolite causal analysis",
    )
    parser.add_argument("--gene-csv", required=True, type=str)
    parser.add_argument("--metab-csv", required=True, type=str)
    parser.add_argument("--group-csv", required=True, type=str)
    parser.add_argument("--output-dir", default="results", type=str)
    parser.add_argument("--random-state", default=42, type=int)
    parser.add_argument("--missing-feature-threshold", default=0.5, type=float)
    parser.add_argument("--knn-neighbors", default=5, type=int)
    parser.add_argument("--trans-log2", action="store_true", default=False)
    parser.add_argument("--no-metab-log2", action="store_true", default=False)
    parser.add_argument("--max-lag", default=3, type=int)
    parser.add_argument("--n-pcs", default=2, type=int)
    parser.add_argument("--prescreen-top-k", default=500, type=int)
    parser.add_argument("--orthogonal-model", default="ridge", type=str)
    parser.add_argument("--crossfit", default="leave-one-environment-out", type=str)
    parser.add_argument("--gamma-grid", default="1,2,4,8,16", type=str)
    parser.add_argument("--target-q", default=10, type=int)
    parser.add_argument("--target-pfer", default=1.0, type=float)
    parser.add_argument("--pi-threshold", default=None, type=float)
    parser.add_argument("--cpss-repeats", default=50, type=int)
    parser.add_argument("--lambda-grid-size", default=24, type=int)
    parser.add_argument("--group-lasso-max-iter", default=1000, type=int)
    parser.add_argument("--group-lasso-tol", default=1e-5, type=float)
    parser.add_argument("--known-salt-gene-file", default=None, type=str)
    parser.add_argument("--n-threads", default=-1, type=int)
    parser.add_argument("--log-level", default="INFO", type=str)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    gamma_grid = tuple(float(value.strip()) for value in args.gamma_grid.split(",") if value.strip())
    cfg = AnalysisConfig(
        output_dir=args.output_dir,
        group_table_path=args.group_csv,
        random_state=args.random_state,
        missing_feature_threshold=args.missing_feature_threshold,
        knn_neighbors=args.knn_neighbors,
        trans_log2=args.trans_log2,
        metab_log2=not args.no_metab_log2,
        max_lag=args.max_lag,
        n_pcs=args.n_pcs,
        prescreen_top_k=args.prescreen_top_k,
        orthogonal_model=args.orthogonal_model,
        crossfit=args.crossfit,
        gamma_grid=gamma_grid,
        target_q=args.target_q,
        target_pfer=args.target_pfer,
        pi_threshold=args.pi_threshold,
        cpss_repeats=args.cpss_repeats,
        lambda_grid_size=args.lambda_grid_size,
        group_lasso_max_iter=args.group_lasso_max_iter,
        group_lasso_tol=args.group_lasso_tol,
        known_salt_gene_file=args.known_salt_gene_file,
        n_threads=args.n_threads,
        log_level=args.log_level,
    )

    adata = load_as_anndata(
        gene_path=args.gene_csv,
        metab_path=args.metab_csv,
        group_table_path=args.group_csv,
    )
    adata = preprocess_adata(
        adata,
        scale=True,
        missing_feature_threshold=cfg.missing_feature_threshold,
        knn_neighbors=cfg.knn_neighbors,
        trans_log2=cfg.trans_log2,
        metab_log2=cfg.metab_log2,
    )

    engine = MultiOmicsEngine(adata, cfg)
    engine.run_all()

    h5ad_path = Path(cfg.output_dir) / "AOI_Final_State.h5ad"
    engine.adata.write_h5ad(h5ad_path)
    print(f"Final state saved to: {h5ad_path}")


if __name__ == "__main__":
    main()
