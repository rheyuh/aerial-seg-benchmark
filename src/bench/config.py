"""Typed experiment and data configs loaded from YAML.

Unknown keys raise, so a typo in a config file fails loudly instead of being ignored.
"""

from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator
from pyproj import CRS

SPLIT_NAMES = ("train", "val", "test")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DataConfig(StrictModel):
    """Settings for `bench.cli prepare`: study area, imagery source, tiling and splits."""

    raw_dir: Path
    processed_dir: Path
    manifests_dir: Path
    crs: str = Field(description="Target projected, metric CRS, e.g. 'EPSG:2193'")
    aoi_bounds: tuple[float, float, float, float] = Field(
        description="Study area as (xmin, ymin, xmax, ymax) in `crs` units"
    )
    imagery_collection: str = Field(description="HTTPS URL of the imagery STAC collection.json")
    outlines_layer: str = Field(description="HTTPS URL of the building outlines ArcGIS layer")
    target_gsd: float = Field(
        gt=0, description="Working pixel size in metres (tiles are read at this)"
    )
    tile_size: int = Field(gt=0, description="Tile edge length in pixels; tiles never overlap")
    splits: dict[str, tuple[int, int]] = Field(
        description="Tile-column range per split, inclusive, west to east: train, val, test"
    )
    notes: str = ""

    @field_validator("crs")
    @classmethod
    def crs_is_projected_metres(cls, value: str) -> str:
        crs = CRS.from_user_input(value)
        if not crs.is_projected:
            raise ValueError(f"{value} is not a projected CRS")
        units = {axis.unit_name for axis in crs.axis_info}
        if units != {"metre"}:
            raise ValueError(f"{value} axis units are {units}, expected metres")
        return value

    @field_validator("aoi_bounds")
    @classmethod
    def bounds_ordered(
        cls, value: tuple[float, float, float, float]
    ) -> tuple[float, float, float, float]:
        xmin, ymin, xmax, ymax = value
        if not (xmin < xmax and ymin < ymax):
            raise ValueError(f"aoi_bounds must be (xmin, ymin, xmax, ymax), got {value}")
        return value

    @field_validator("splits")
    @classmethod
    def splits_are_contiguous_blocks(
        cls, value: dict[str, tuple[int, int]]
    ) -> dict[str, tuple[int, int]]:
        if list(value) != list(SPLIT_NAMES):
            raise ValueError(f"splits must be {list(SPLIT_NAMES)} in that order, got {list(value)}")
        expected_start = 0
        for name, (first, last) in value.items():
            if first != expected_start or last < first:
                raise ValueError(
                    f"splits.{name} = {[first, last]}: blocks must start at column 0, "
                    "run west to east and leave no gaps or overlaps"
                )
            expected_start = last + 1
        return value

    @field_validator("imagery_collection")
    @classmethod
    def collection_is_https_json(cls, value: str) -> str:
        if not (value.startswith("https://") and value.endswith("/collection.json")):
            raise ValueError("imagery_collection must be an https URL ending in /collection.json")
        return value

    @field_validator("outlines_layer")
    @classmethod
    def layer_is_feature_server(cls, value: str) -> str:
        if not (value.startswith("https://") and "/FeatureServer/" in value):
            raise ValueError("outlines_layer must be an https ArcGIS FeatureServer layer URL")
        return value.rstrip("/")


class ExperimentConfig(StrictModel):
    """One experiment = one config file (train, predict and evaluate)."""

    name: str
    model: Literal["yolo", "sam"]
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
