"""Command-line entry point: `python -m bench.cli <command> --config <file>`."""

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from bench.config import DataConfig, ExperimentConfig, load_config


def cmd_prepare(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, DataConfig)
    raise NotImplementedError(f"prepare is not implemented yet (Task 2); config ok: {cfg}")


def cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"train is not implemented yet (Tasks 5-7); config ok: {cfg.name}")


def cmd_predict(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"predict is not implemented yet (Tasks 5-7); config ok: {cfg.name}")


def cmd_evaluate(args: argparse.Namespace) -> int:
    cfg = load_config(args.config, ExperimentConfig)
    raise NotImplementedError(f"evaluate is not implemented yet (Task 4); config ok: {cfg.name}")


def cmd_report(args: argparse.Namespace) -> int:
    raise NotImplementedError("report is not implemented yet (Task 10)")


COMMANDS: dict[str, tuple[Callable[[argparse.Namespace], int], str, bool]] = {
    # name: (handler, help text, needs --config)
    "prepare": (cmd_prepare, "Reproject, tile, split and write COCO annotations", True),
    "train": (cmd_train, "Train a model for one experiment config", True),
    "predict": (cmd_predict, "Predict on test tiles and write COCO JSON", True),
    "evaluate": (cmd_evaluate, "Score predictions and write results/<run_id>/metrics.json", True),
    "report": (cmd_report, "Aggregate results/ into tables and figures", False),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (handler, help_text, needs_config) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text, description=help_text)
        if needs_config:
            p.add_argument("--config", type=Path, required=True, help="Path to a YAML config")
        p.set_defaults(handler=handler)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
