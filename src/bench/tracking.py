"""MLflow run logging: config, git commit and data manifest hash for every run."""

import hashlib
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import mlflow

from bench.config import ExperimentConfig

DEFAULT_TRACKING_DIR = Path("mlruns")


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"File to hash not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(repo_dir: Path = Path(".")) -> tuple[str, bool]:
    """Return (commit hash, whether the working tree has uncommitted changes)."""

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=repo_dir, check=True, capture_output=True, text=True
        ).stdout

    commit = git("rev-parse", "HEAD").strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no").strip())
    return commit, dirty


def flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts to dotted keys, since MLflow params are flat."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{full}."))
        else:
            out[full] = value
    return out


@contextmanager
def start_run(
    cfg: ExperimentConfig,
    config_path: Path,
    stage: str,
    tracking_dir: Path = DEFAULT_TRACKING_DIR,
    repo_dir: Path = Path("."),
) -> Iterator[mlflow.ActiveRun]:
    """Open an MLflow run tagged with everything needed to reproduce it.

    A dirty working tree is allowed (handy while developing) but is tagged, and the
    uncommitted diff is saved with the run so the exact code can be recovered.
    """
    commit, dirty = git_state(repo_dir)
    manifest_hash = file_sha256(cfg.data_manifest)

    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tracking_dir.resolve() / 'mlflow.db'}")
    experiment = mlflow.get_experiment_by_name(cfg.name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else mlflow.create_experiment(
            cfg.name, artifact_location=(tracking_dir.resolve() / "artifacts").as_uri()
        )
    )

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{stage}-seed{cfg.seed}") as run:
        mlflow.set_tags(
            {
                "stage": stage,
                "model": cfg.model,
                "git_commit": commit,
                "git_dirty": str(dirty),
                "data_manifest": str(cfg.data_manifest),
                "data_manifest_sha256": manifest_hash,
            }
        )
        mlflow.log_params(flatten(cfg.model_dump(mode="json")))
        mlflow.log_artifact(str(config_path), artifact_path="config")
        if dirty:
            diff = subprocess.run(
                ["git", "diff", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True
            ).stdout
            mlflow.log_text(diff, "git/uncommitted.diff")
        yield run
