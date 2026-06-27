"""OmicsPrism — transcriptome-metabolome association analysis.

Core association pipeline:
CSV loading → preprocessing → three-way screening → ElasticNet/XGBoost
→ RRA aggregation → edge-weight calculation → network table export.
"""

from .config import AnalysisConfig
from .core import MultiOmicsEngine
from .io import load_as_anndata, preprocess_adata, read_h5ad

__version__ = "0.5.0"

__all__ = [
    "AnalysisConfig",
    "MultiOmicsEngine",
    "load_as_anndata",
    "preprocess_adata",
    "read_h5ad",
    "__version__",
]
