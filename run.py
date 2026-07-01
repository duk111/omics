#!/usr/bin/env python3
"""Command-line entry point for the OmicsPrism FAITH-Net pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omicsprism.config import AnalysisConfig
from omicsprism.core import MultiOmicsEngine
from omicsprism.io import load_as_anndata, preprocess_adata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OmicsPrism FAITH-Net gene-metabolite causal candidate analysis",
    )
    parser.add_argument("--gene-csv", required=True, type=str)
    parser.add_argument("--metab-csv", required=True, type=str)
    parser.add_argument("--group-csv", required=True, type=str)
    parser.add_argument("--output-dir", default="results", type=str)
    parser.add_argument("--random-state", default=42, type=int)
    parser.add_argument("--missing-feature-threshold", default=0.5, type=float)
    parser.add_argument("--knn-neighbors", default=5, type=int)
    parser.add_argument("--trans-log2", action="store_true", default=False)
    parser.add_argument("--metab-log2", action="store_true", default=False)
    parser.add_argument("--max-lag", default=3, type=int)
    parser.add_argument("--n-pcs", default=2, type=int)
    parser.add_argument("--candidate-top-corr", default=300, type=int)
    parser.add_argument("--candidate-top-lag", default=300, type=int)
    parser.add_argument("--candidate-top-mi", default=300, type=int)
    parser.add_argument("--max-candidate-genes", default=300, type=int)
    parser.add_argument("--orthogonal-model", default="ridge", type=str)
    parser.add_argument("--crossfit", default="leave-one-environment-out", type=str)
    parser.add_argument("--bootstrap", default=100, type=int)
    parser.add_argument("--faith-q", default=50, type=int)
    parser.add_argument("--faith-rho2", default=0.5, type=float)
    parser.add_argument("--faith-rho3", default=0.2, type=float)
    parser.add_argument("--faith-pi-thr", default=0.75, type=float)
    parser.add_argument("--faith-fista-max-iter", default=300, type=int)
    parser.add_argument("--faith-min-metabolite-support", default=2, type=int)
    parser.add_argument("--known-salt-gene-file", default=None, type=str)
    parser.add_argument("--n-threads", default=-1, type=int)
    parser.add_argument("--log-level", default="INFO", type=str)
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    cfg = AnalysisConfig(
        output_dir=args.output_dir,
        group_table_path=args.group_csv,
        random_state=args.random_state,
        missing_feature_threshold=args.missing_feature_threshold,
        knn_neighbors=args.knn_neighbors,
        trans_log2=args.trans_log2,
        metab_log2=args.metab_log2,
        max_lag=args.max_lag,
        n_pcs=args.n_pcs,
        candidate_top_corr=args.candidate_top_corr,
        candidate_top_lag=args.candidate_top_lag,
        candidate_top_mi=args.candidate_top_mi,
        max_candidate_genes=args.max_candidate_genes,
        orthogonal_model=args.orthogonal_model,
        crossfit=args.crossfit,
        bootstrap=args.bootstrap,
        min_stability=0.0,
        min_edge_score=0.0,
        faith_q=args.faith_q,
        faith_rho2=args.faith_rho2,
        faith_rho3=args.faith_rho3,
        faith_pi_thr=args.faith_pi_thr,
        faith_fista_max_iter=args.faith_fista_max_iter,
        faith_min_metabolite_support=args.faith_min_metabolite_support,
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

    h5ad_path = Path(cfg.output_dir) / "FAITH_Final_State.h5ad"
    engine.adata.write_h5ad(h5ad_path)
    print(f"Final state saved to: {h5ad_path}")


if __name__ == "__main__":
    main()
