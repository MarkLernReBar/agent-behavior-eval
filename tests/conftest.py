"""Shared helpers for the test suite."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + existing if existing else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


@pytest.fixture
def run_cli():
    """Invoke the real CLI as a subprocess, with the package importable."""

    def run(*args: object, cwd: Path | None = None, stdin_text: str | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "agent_behavior_eval.cli", *(str(arg) for arg in args)],
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            input=stdin_text,
            timeout=300,
            env=_env(),
            check=False,
        )

    return run


@pytest.fixture
def python_env() -> dict[str, str]:
    return _env()
