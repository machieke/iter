"""The actual Iter tool process may use Python 3.8, independently of the worker."""

import os
import subprocess
from pathlib import Path

import pytest


def test_atom_tool_imports_in_actual_system_interpreter():
    interpreter = Path("/usr/bin/python3")
    if not interpreter.exists():
        pytest.skip("System agent interpreter is unavailable")
    env = dict(os.environ)
    env.pop("ITER_SEMANTIC_CONFIG", None)
    result = subprocess.run(
        [
            str(interpreter),
            "-c",
            "import perception.atom_service, perception.atom_pipeline; from tools.semantic_atoms import run; print(run('status','{}'))",
        ],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "Contextual AtomSpace is disabled."
