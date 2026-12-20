from pathlib import Path
from types import SimpleNamespace

import pytest

from bench.config import ExperimentConfig, load_config
from bench.models.yolo import f1, summarize, train_args

REPO = Path(__file__).parents[1]


def cfg(**changes: object) -> ExperimentConfig:
    base = load_config(REPO / "configs" / "yolo.yaml", ExperimentConfig)
    return base.model_copy(update=changes)


def test_repo_config_builds_train_args() -> None:
    args = train_args(cfg(), Path("/d/dataset.yaml"), Path("/runs"))
    assert args["data"] == "/d/dataset.yaml"
    assert args["project"] == "/runs"
    assert args["name"] == "yolo11n-seg-full"
    assert args["seed"] == 0 and args["deterministic"] is True and args["exist_ok"] is False
    assert args["imgsz"] == 640
    assert "weights" not in args


def test_relative_runs_dir_is_made_absolute() -> None:
    args = train_args(cfg(), Path("d.yaml"), Path("runs"))
    assert Path(args["project"]).is_absolute()  # else Ultralytics writes to runs/segment/runs/


def test_params_may_not_override_reserved_args() -> None:
    bad = cfg(params={"weights": "yolo11n-seg.pt", "seed": 1, "data": "x.yaml"})
    with pytest.raises(ValueError, match=r"\['data', 'seed'\]"):
        train_args(bad, Path("d.yaml"), Path("runs"))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"model": "sam"}, "not 'yolo'"),
        ({"label_budget": 0.25}, "out of scope"),
        ({"params": {"epochs": 1}}, "params.weights"),
    ],
)
def test_train_args_rejects_bad_configs(changes: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        train_args(cfg(**changes), Path("d.yaml"), Path("runs"))


def test_f1() -> None:
    assert f1(0.5, 0.5) == 0.5
    assert f1(1.0, 0.5) == pytest.approx(2 / 3)
    assert f1(0.0, 0.0) == 0.0


def test_summarize_rounds_and_adds_f1() -> None:
    m = SimpleNamespace(map50=0.71234, map=0.45678, mp=0.8, mr=0.6)
    out = summarize(m, m, {"inference": 3.14159})
    assert out["mask"] == {
        "map50": 0.7123,
        "map50_95": 0.4568,
        "precision": 0.8,
        "recall": 0.6,
        "f1": 0.6857,
    }
    assert out["speed_ms_per_tile"] == {"inference": 3.14}
