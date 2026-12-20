from pathlib import Path

import pytest
from pydantic import ValidationError

from bench.config import DataConfig, ExperimentConfig, load_config

VALID_EXPERIMENT = """\
name: yolo-full
model: yolo
seed: 0
label_budget: 1.0
data_manifest: data/manifests/split.json
params:
  epochs: 50
  lr: 0.001
notes: baseline
"""


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "cfg.yaml"
    path.write_text(text)
    return path


def test_loads_valid_experiment(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, VALID_EXPERIMENT), ExperimentConfig)
    assert cfg.model == "yolo"
    assert cfg.data_manifest == Path("data/manifests/split.json")
    assert cfg.params == {"epochs": 50, "lr": 0.001}


def test_unknown_key_raises(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="seeed"):
        load_config(write(tmp_path, VALID_EXPERIMENT + "seeed: 1\n"), ExperimentConfig)


def test_unknown_model_raises(tmp_path: Path) -> None:
    text = VALID_EXPERIMENT.replace("model: yolo", "model: maskrcnn")
    with pytest.raises(ValidationError, match="model"):
        load_config(write(tmp_path, text), ExperimentConfig)


@pytest.mark.parametrize("budget", ["0", "1.5", "-0.1"])
def test_label_budget_out_of_range_raises(tmp_path: Path, budget: str) -> None:
    text = VALID_EXPERIMENT.replace("label_budget: 1.0", f"label_budget: {budget}")
    with pytest.raises(ValidationError, match="label_budget"):
        load_config(write(tmp_path, text), ExperimentConfig)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml", ExperimentConfig)


def test_non_mapping_yaml_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="mapping"):
        load_config(write(tmp_path, "- just\n- a list\n"), ExperimentConfig)


VALID_DATA = """\
raw_dir: data/raw
processed_dir: data/processed
manifests_dir: data/manifests
crs: EPSG:2193
aoi_bounds: [1567000, 5177500, 1571000, 5180500]
imagery_collection: https://example.com/imagery/collection.json
outlines_layer: https://example.com/arcgis/rest/services/B/FeatureServer/0
target_gsd: 0.15
tile_size: 640
splits:
  train: [0, 26]
  val: [27, 32]
  test: [33, 40]
"""


def test_loads_valid_data_config(tmp_path: Path) -> None:
    cfg = load_config(write(tmp_path, VALID_DATA), DataConfig)
    assert cfg.aoi_bounds == (1567000, 5177500, 1571000, 5180500)


def test_repo_data_config_is_valid() -> None:
    load_config(Path(__file__).parents[1] / "configs" / "data.yaml", DataConfig)


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("target_gsd: 0.15", "target_gsd: 0", "target_gsd"),
        ("tile_size: 640", "tile_size: 640\ntile_overlap: 64", "tile_overlap"),  # removed field
        ("EPSG:2193", "EPSG:4326", "not a projected CRS"),  # degrees
        ("EPSG:2193", "EPSG:2227", "expected metres"),  # US survey feet
        ("[1567000, 5177500, 1571000, 5180500]", "[1571000, 5177500, 1567000, 5180500]", "xmin"),
        ("https://example.com/imagery/collection.json", "s3://bucket/collection.json", "https"),
        ("services/B/FeatureServer/0", "services/B/MapServer/0", "FeatureServer"),
        ("val: [27, 32]", "val: [28, 32]", "no gaps"),  # column 27 in no split
        ("val: [27, 32]", "val: [26, 32]", "no gaps"),  # column 26 in two splits
        ("train: [0, 26]", "train: [1, 26]", "column 0"),
        ("  test: [33, 40]\n", "", "in that order"),  # missing split
    ],
)
def test_data_config_rejects_bad_values(tmp_path: Path, old: str, new: str, field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        load_config(write(tmp_path, VALID_DATA.replace(old, new)), DataConfig)
