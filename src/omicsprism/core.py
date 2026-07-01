from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from . import config
from .faith import load_known_genes, run_faith_net
from .outputs import OBSOLETE_TABLE_FILES, TABLE_FILE_PREFIXES
from .utils import get_logger, log_step, safe_mkdir, write_json

logger = get_logger()


class MultiOmicsEngine:
    """Core analysis engine for the FAITH-Net causal candidate workflow."""

    def __init__(self, adata: ad.AnnData, cfg: config.AnalysisConfig):
        self.plot_adata = adata.copy()
        self.adata = adata.copy()
        self.config = cfg
        self._validate_adata()

        self._obs_names = self.adata.obs_names.astype(str)
        self._gene_names = np.asarray(self.adata.var_names, dtype=str)
        self._gene_matrix = np.asarray(self.adata.X, dtype=np.float32)
        self._metabolomics_df = self._coerce_metabolomics_df()
        self._metabolite_names = np.asarray(self.adata.uns["metabolite_names"], dtype=str)

        self.ml_results: dict[str, object] = {
            "metabolite_summary": pd.DataFrame(),
            "causal_network": pd.DataFrame(),
            "all_edges": pd.DataFrame(),
            "gene_ranking": pd.DataFrame(),
            "known_gene_validation": pd.DataFrame(),
            "gamma_sensitivity": pd.DataFrame(),
            "metadata": {},
        }
        self.run_metadata: dict[str, object] = {
            "n_samples": int(self.adata.n_obs),
            "n_genes": int(self.adata.n_vars),
            "n_metabolites": int(len(self.adata.uns.get("metabolite_names", []))),
            "n_plot_samples": int(self.plot_adata.n_obs),
            "preprocess_summary": self.adata.uns.get("preprocess_summary", {}),
        }

    def _validate_adata(self) -> None:
        if self.adata.n_obs < 3:
            raise ValueError("At least 3 samples are required to run FAITH-Net.")
        if self.adata.n_vars < 2:
            raise ValueError("At least 2 genes are required to run FAITH-Net.")
        if "metabolomics" not in self.adata.obsm and "metabolomics_scaled" not in self.adata.obsm:
            raise KeyError("AnnData must contain metabolomics data in obsm['metabolomics'].")
        if len(self.adata.uns.get("metabolite_names", [])) == 0:
            raise ValueError("adata.uns['metabolite_names'] is empty.")
        required_obs = {"variety", "treatment", "time", "replicate", "environment"}
        missing_obs = sorted(required_obs.difference(self.adata.obs.columns))
        if missing_obs:
            raise ValueError(
                "FAITH-Net requires parsed sample metadata in adata.obs. "
                f"Missing columns: {missing_obs}."
            )

    def _coerce_metabolomics_df(self) -> pd.DataFrame:
        metabolites = [str(name) for name in self.adata.uns["metabolite_names"]]
        metab_df = self.adata.obsm.get("metabolomics_scaled", self.adata.obsm["metabolomics"])
        if isinstance(metab_df, pd.DataFrame):
            result = metab_df.copy(deep=False)
        else:
            result = pd.DataFrame(
                np.asarray(metab_df, dtype=np.float32),
                index=self._obs_names,
                columns=metabolites,
            )
        result.index = self._obs_names
        result.columns = metabolites
        return result

    def gene_expression_df(self) -> pd.DataFrame:
        return pd.DataFrame(self._gene_matrix, index=self._obs_names, columns=self._gene_names)

    def metabolomics_df(self) -> pd.DataFrame:
        return self._metabolomics_df.copy(deep=False)

    def run_all(self) -> None:
        logger.info("=" * 80)
        logger.info("OmicsPrism Core - FAITH-Net Analysis Started")
        logger.info("=" * 80)

        with log_step(logger, "FAITH-Net causal candidate modeling"):
            self._run_association_analysis()

        with log_step(logger, "Saving outputs"):
            self.save_results()

        logger.info("All analyses finished. Results saved to: %s", self.config.output_dir)

    def _run_association_analysis(self) -> None:
        known_genes = load_known_genes(self.config.known_salt_gene_file)
        self.ml_results = run_faith_net(self.adata, self.config, known_genes=known_genes)

    def save_results(self) -> None:
        out_dir = safe_mkdir(self.config.output_dir)
        for filename in OBSOLETE_TABLE_FILES:
            path = out_dir / filename
            if path.exists():
                path.unlink()

        for result_key, filename in TABLE_FILE_PREFIXES.items():
            table = self.ml_results.get(result_key, pd.DataFrame())
            if isinstance(table, pd.DataFrame):
                table.to_csv(out_dir / filename, index=False)

        faith_metadata = self.ml_results.get("metadata", {})
        if isinstance(faith_metadata, dict):
            self.run_metadata.update(faith_metadata)

        write_json(
            {
                "config": self.config.to_dict(),
                "summary": self.run_metadata,
            },
            out_dir / "analysis_metadata.json",
        )

        logger.info("FAITH-Net result tables have been exported to %s", out_dir)
