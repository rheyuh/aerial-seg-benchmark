import subprocess
import sys

import pytest

from bench.cli import COMMANDS, build_parser


def test_help_lists_all_commands() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "bench.cli", "--help"], check=True, capture_output=True, text=True
    ).stdout
    assert {"prepare", "train", "predict", "evaluate", "report"} <= COMMANDS.keys()
    for name in COMMANDS:
        assert name in out


@pytest.mark.parametrize("name", [n for n, (_, _, needs) in COMMANDS.items() if needs])
def test_config_required(name: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([name])


def test_report_takes_no_config() -> None:
    args = build_parser().parse_args(["report"])
    assert args.command == "report"


def test_processed_dir_override() -> None:
    args = build_parser().parse_args(
        ["prepare", "--config", "c.yaml", "--processed-dir", "/content/processed"]
    )
    assert str(args.processed_dir) == "/content/processed"
    assert build_parser().parse_args(["qa-tiles", "--config", "c.yaml"]).sample == 6


def test_train_and_evaluate_need_dataset() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["train", "--config", "c.yaml", "--runs-dir", "runs"])
    args = build_parser().parse_args(
        ["evaluate", "--config", "c.yaml", "--dataset", "d.yaml", "--weights", "best.pt"]
    )
    assert args.out is None  # defaults to results/<config name>


def test_export_yolo_options() -> None:
    args = build_parser().parse_args(
        ["export-yolo", "--config", "c.yaml", "--processed-dir", "/content/processed"]
    )
    assert args.out is None  # defaults to <processed-dir>/yolo
    assert str(args.processed_dir) == "/content/processed"
