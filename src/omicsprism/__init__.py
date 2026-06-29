"""OmicsPrism - AOI-Net transcriptome-metabolome causal analysis."""

__version__ = "0.6.0"

__all__ = [
    "AnalysisConfig",
    "MultiOmicsEngine",
    "attach_sample_schema",
    "load_as_anndata",
    "parse_sample_name",
    "preprocess_adata",
    "read_h5ad",
    "run_aoinet",
    "run_loenet",
    "__version__",
]


def __getattr__(name: str):
    if name == "AnalysisConfig":
        from .config import AnalysisConfig

        return AnalysisConfig
    if name == "MultiOmicsEngine":
        from .core import MultiOmicsEngine

        return MultiOmicsEngine
    if name in {"load_as_anndata", "preprocess_adata", "read_h5ad"}:
        from . import io

        return getattr(io, name)
    if name in {"attach_sample_schema", "parse_sample_name"}:
        from . import sample_schema

        return getattr(sample_schema, name)
    if name == "run_aoinet":
        from .aoinet import run_aoinet

        return run_aoinet
    if name == "run_loenet":
        from .loenet import run_loenet

        return run_loenet
    raise AttributeError(f"module 'omicsprism' has no attribute {name!r}")
