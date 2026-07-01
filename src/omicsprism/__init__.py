"""OmicsPrism - FAITH-Net transcriptome-metabolome causal candidate analysis."""

from .config import AnalysisConfig
from .sample_schema import attach_sample_schema, parse_sample_name

__version__ = "0.6.0"


def __getattr__(name: str):
    if name == "MultiOmicsEngine":
        from .core import MultiOmicsEngine

        return MultiOmicsEngine
    if name in {"load_as_anndata", "preprocess_adata", "read_h5ad"}:
        from . import io

        return getattr(io, name)
    if name == "run_faith_net":
        from .faith import run_faith_net

        return run_faith_net
    raise AttributeError(f"module 'omicsprism' has no attribute {name!r}")

__all__ = [
    "AnalysisConfig",
    "MultiOmicsEngine",
    "attach_sample_schema",
    "load_as_anndata",
    "parse_sample_name",
    "preprocess_adata",
    "read_h5ad",
    "run_faith_net",
    "__version__",
]
