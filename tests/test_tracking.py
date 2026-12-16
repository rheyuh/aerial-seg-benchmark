import subprocess
from pathlib import Path

import mlflow
import pytest

from bench.config import ExperimentConfig
from bench.tracking import file_sha256, flatten, start_run


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A throwaway git repo with one commit, a manifest and a config file."""
    git(tmp_path, "init", "-q")
    (tmp_path / "manifest.json").write_text('{"tiles": ["a", "b"]}')
    (tmp_path / "exp.yaml").write_text("name: test\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-q", "-m", "init")
    return tmp_path


def make_cfg(repo: Path) -> ExperimentConfig:
    return ExperimentConfig(
        name="test-exp",
        model="yolo",
        seed=1,
        label_budget=0.25,
        data_manifest=repo / "manifest.json",
        params={"opt": {"lr": 0.01}},
    )


def test_flatten_nested() -> None:
    assert flatten({"a": 1, "b": {"c": 2, "d": {"e": 3}}}) == {"a": 1, "b.c": 2, "b.d.e": 3}


def test_file_sha256_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        file_sha256(tmp_path / "missing")


def test_run_logs_config_git_and_manifest(repo: Path) -> None:
    cfg = make_cfg(repo)
    with start_run(cfg, repo / "exp.yaml", "train", repo / "mlruns", repo) as run:
        run_id = run.info.run_id

    logged = mlflow.get_run(run_id).data
    assert logged.tags["git_commit"] == git(repo, "rev-parse", "HEAD")
    assert logged.tags["git_dirty"] == "False"
    assert logged.tags["data_manifest_sha256"] == file_sha256(repo / "manifest.json")
    assert logged.params["params.opt.lr"] == "0.01"
    assert logged.params["label_budget"] == "0.25"
    artifacts = [
        a.path for a in mlflow.artifacts.list_artifacts(run_id=run_id, artifact_path="config")
    ]
    assert artifacts == ["config/exp.yaml"]


def test_dirty_tree_is_tagged_and_diff_saved(repo: Path) -> None:
    (repo / "exp.yaml").write_text("name: changed\n")
    with start_run(make_cfg(repo), repo / "exp.yaml", "train", repo / "mlruns", repo) as run:
        run_id = run.info.run_id

    assert mlflow.get_run(run_id).data.tags["git_dirty"] == "True"
    diff = mlflow.artifacts.load_text(f"runs:/{run_id}/git/uncommitted.diff")
    assert "name: changed" in diff


def test_missing_manifest_raises_before_run(repo: Path) -> None:
    (repo / "manifest.json").unlink()
    with (
        pytest.raises(FileNotFoundError),
        start_run(make_cfg(repo), repo / "exp.yaml", "train", repo / "mlruns", repo),
    ):
        pass
