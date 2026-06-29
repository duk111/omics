"""OmicsPrism - LOENet transcriptome-metabolome causal candidate analysis."""

from .config import AnalysisConfig
from .core import MultiOmicsEngine
from .io import load_as_anndata, preprocess_adata, read_h5ad
from .loenet import run_loenet
from .sample_schema import attach_sample_schema, parse_sample_name

__version__ = "0.6.0"

__all__ = [
    "AnalysisConfig",
    "MultiOmicsEngine",
    "attach_sample_schema",
    "load_as_anndata",
    "parse_sample_name",
    "preprocess_adata",
    "read_h5ad",
    "run_loenet",
    "__version__",
]
