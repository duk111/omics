from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import anndata as ad


@dataclass(frozen=True)
class SampleInfo:
    sample_id: str
    variety: str
    treatment: str
    time: int
    replicate: int
    environment: str


_SAMPLE_PATTERN = re.compile(r"^([HJ])([SC])(\d{2})_R(\d+)$")


def parse_sample_name(sample_id: str) -> SampleInfo:
    """Parse sample IDs such as HS04_R1 into FAITH-Net metadata fields."""
    clean_id = str(sample_id).strip()
    match = _SAMPLE_PATTERN.match(clean_id)
    if match is None:
        raise ValueError(
            "Invalid sample name for FAITH-Net. Expected format like HS04_R1, "
            f"got: {sample_id!r}."
        )

    variety, treatment, time_str, replicate_str = match.groups()
    return SampleInfo(
        sample_id=clean_id,
        variety=variety,
        treatment=treatment,
        time=int(time_str),
        replicate=int(replicate_str),
        environment=f"{variety}{treatment}",
    )


def attach_sample_schema(adata: "ad.AnnData") -> "ad.AnnData":
    """Attach parsed FAITH-Net sample metadata to ``adata.obs``."""
    result = adata.copy()
    infos = [parse_sample_name(sample_id) for sample_id in result.obs_names.astype(str)]
    result.obs["sample_id"] = [info.sample_id for info in infos]
    result.obs["variety"] = [info.variety for info in infos]
    result.obs["treatment"] = [info.treatment for info in infos]
    result.obs["time"] = [info.time for info in infos]
    result.obs["replicate"] = [info.replicate for info in infos]
    result.obs["environment"] = [info.environment for info in infos]
    return result


__all__ = ["SampleInfo", "attach_sample_schema", "parse_sample_name"]
