"""Typed experiment and data configs loaded from YAML.

Unknown keys raise, so a typo in a config file fails loudly instead of being ignored.
"""

from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(StrictModel):
    """Settings for `bench.cli prepare`: reprojection, tiling and splits."""

    raw_dir: Path
    processed_dir: Path
    manifests_dir: Path
    crs: str = Field(description="Target projected, metric CRS, e.g. 'EPSG:32750'")
    tile_size: int = Field(gt=0, description="Tile edge length in pixels")
    tile_overlap: int = Field(ge=0, description="Overlap in pixels, used at inference only")
    notes: str = ""


class ExperimentConfig(StrictModel):
    """One experiment = one config file (train, predict and evaluate)."""

    name: str
    model: Literal["yolo", "maskrcnn", "sam", "unet"]
    seed: int
    label_budget: float = Field(gt=0, le=1, description="Fraction of training labels used")
    data_manifest: Path = Field(description="Manifest file whose hash is logged with the run")
    params: dict[str, Any] = Field(
        default_factory=dict,
        description="Model-specific hyperparameters, validated by each model wrapper",
    )
    notes: str = Field("", description="Hypothesis for this run")


ConfigT = TypeVar("ConfigT", bound=StrictModel)


def load_config(path: Path, schema: type[ConfigT]) -> ConfigT:
    """Read a YAML file and validate it against `schema`."""
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"Config {path} must be a YAML mapping, got {type(raw).__name__}")
    return schema.model_validate(raw)
