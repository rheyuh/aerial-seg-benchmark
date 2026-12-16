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
    text = VALID_EXPERIMENT.replace("model: yolo", "model: detr")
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


def test_data_config_rejects_negative_overlap(tmp_path: Path) -> None:
    text = """\
raw_dir: data/raw
processed_dir: data/processed
manifests_dir: data/manifests
crs: EPSG:32750
tile_size: 512
tile_overlap: -1
"""
    with pytest.raises(ValidationError, match="tile_overlap"):
        load_config(write(tmp_path, text), DataConfig)
