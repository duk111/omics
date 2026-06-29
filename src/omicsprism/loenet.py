from __future__ import annotations

from typing import Iterable

import anndata as ad

from .aoinet import load_known_genes, run_aoinet


def run_loenet(adata: ad.AnnData, config, known_genes: Iterable[str] = ()) -> dict[str, object]:
    """Compatibility wrapper.

    The scheme-2 branch replaces the old LOENet scoring pipeline with AOI-Net.
    External imports of ``run_loenet`` are routed to the new implementation.
    """
    return run_aoinet(adata, config, known_genes=known_genes)


__all__ = ["load_known_genes", "run_loenet"]
