#!/usr/bin/env python3
"""Simple entry point for the OmicsPrism association pipeline.

Usage:
    python run.py \\
        --gene-csv data/raw_count.csv \\
        --metab-csv data/metab.csv \\
        --group-csv data/group.csv \\
        --output-dir results \\
        [--screen-top-k 1000] \\
        [--fdr-alpha 0.05] \\
        [--selection-ratio 0.20]

Produces:
    results/T01_Metabolite_Association_Summary.csv
    results/T02_High_Confidence_Network.csv
    results/T03_Key_Gene_Summary.csv
    results/analysis_metadata.json
    results/OmicsPrism_Final_State.h5ad
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from omicsprism import AnalysisConfig, MultiOmicsEngine, load_as_anndata, preprocess_adata


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="OmicsPrism — gene-metabolite association analysis",
    )
    parser.add_argument(
        "--gene-csv", required=True, type=str,
        help="Path to the gene expression CSV table (features × samples).",
    )
    parser.add_argument(
        "--metab-csv", required=True, type=str,
        help="Path to the metabolite abundance CSV table (features × samples).",
    )
    parser.add_argument(
        "--group-csv", required=True, type=str,
        help="Path to the sample group table (columns: sample_id, group1, group2).",
    )
    parser.add_argument(
        "--output-dir", default="results", type=str,
        help="Directory for output files (default: results).",
    )
    parser.add_argument(
        "--random-state", default=42, type=int,
    )
    parser.add_argument(
        "--missing-feature-threshold", default=0.5, type=float,
    )
    parser.add_argument(
        "--knn-neighbors", default=5, type=int,
    )
    parser.add_argument(
        "--trans-log2", action="store_true", default=False,
    )
    parser.add_argument(
        "--screen-top-k", default=1000, type=int,
    )
    parser.add_argument(
        "--fdr-alpha", default=0.05, type=float,
    )
    parser.add_argument(
        "--selection-ratio", default=0.20, type=float,
    )
    parser.add_argument(
        "--min-features", default=10, type=int,
    )
    parser.add_argument(
        "--max-features", default=50, type=int,
    )
    parser.add_argument(
        "--n-threads", default=-1, type=int,
    )
    parser.add_argument(
        "--log-level", default="INFO", type=str,
    )
    parser.add_argument(
        "--export-audit-tables", action="store_true", default=False,
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    # ------------------------------------------------------------------
    # 1. Build config
    # ------------------------------------------------------------------
    cfg = AnalysisConfig(
        output_dir=args.output_dir,
        group_table_path=args.group_csv,
        random_state=args.random_state,
        missing_feature_threshold=args.missing_feature_threshold,
        knn_neighbors=args.knn_neighbors,
        trans_log2=args.trans_log2,
        screen_top_k_per_method=args.screen_top_k,
        fdr_alpha=args.fdr_alpha,
        selection_ratio=args.selection_ratio,
        min_features=args.min_features,
        max_features=args.max_features,
        n_threads=args.n_threads,
        log_level=args.log_level,
        export_audit_tables=args.export_audit_tables,
    )

    # ------------------------------------------------------------------
    # 2. Load CSV → AnnData → preprocess
    # ------------------------------------------------------------------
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
    )

    # ------------------------------------------------------------------
    # 3. Run association analysis
    # ------------------------------------------------------------------
    engine = MultiOmicsEngine(adata, cfg)
    engine.run_all()

    # ------------------------------------------------------------------
    # 4. Save final AnnData state
    # ------------------------------------------------------------------
    h5ad_path = Path(cfg.output_dir) / "OmicsPrism_Final_State.h5ad"
    engine.adata.write_h5ad(h5ad_path)
    print(f"Final state saved to: {h5ad_path}")


if __name__ == "__main__":
    main()
