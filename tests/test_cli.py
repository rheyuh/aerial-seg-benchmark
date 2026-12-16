import subprocess
import sys

import pytest

from bench.cli import COMMANDS, build_parser


def test_help_lists_all_commands() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "bench.cli", "--help"], check=True, capture_output=True, text=True
    ).stdout
    for name in (
        "manifest",
        "verify-imagery",
        "outlines",
        "prepare",
        "train",
        "predict",
        "evaluate",
        "report",
    ):
        assert name in out


@pytest.mark.parametrize("name", [n for n, (_, _, needs) in COMMANDS.items() if needs])
def test_config_required(name: str) -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([name])


def test_report_takes_no_config() -> None:
    args = build_parser().parse_args(["report"])
    assert args.command == "report"
