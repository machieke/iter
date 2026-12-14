"""Operational monitoring repair: exact allocated blocks and fail-closed errors."""

import os
import subprocess
from pathlib import Path
import pytest
from experiments.semantic.cycle14_supervise import disk_bytes


def test_allocated_blocks_match_du_without_following_external_assets(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    payload = root / "data"
    payload.write_bytes(b"x" * 12000)
    os.link(payload, root / "hardlink")
    outside = tmp_path / "external"
    outside.write_bytes(b"y" * 50000)
    (root / "asset").symlink_to(outside)
    expected = int(
        subprocess.check_output(["du", "-s", "-B1", str(root)], text=True).split()[0]
    )
    assert disk_bytes(root)[0] == expected


def test_vanished_child_is_currently_zero_but_missing_root_fails(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    child = root / "transient"
    child.write_text("x")
    original = Path.lstat

    def transient(path, *args, **kwargs):
        if path == child:
            child.unlink(missing_ok=True)
            raise FileNotFoundError(str(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", transient)
    assert disk_bytes(root)[0] == root.stat().st_blocks * 512
    with pytest.raises(FileNotFoundError):
        disk_bytes(tmp_path / "missing")


def test_permission_failure_is_not_ignored(tmp_path, monkeypatch):
    original = Path.lstat

    def denied(path, *args, **kwargs):
        if path == tmp_path:
            raise PermissionError("denied")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", denied)
    with pytest.raises(PermissionError):
        disk_bytes(tmp_path)
