"""Tests for `scope_command` — the systemd scope of a GUI job's child.

OS-level memory caps were removed: Linux keeps the `systemd-run --scope` wrapper purely for cgroup slice
isolation (`FLEXTOOL_SLICE`), and every other platform runs the command itself. `MemoryWatchdog` (in-process
polling) is the sole memory enforcer on all platforms.

These tests are hermetic: they mock `sys.platform`, `shutil.which`, the slice-probe `subprocess.run`, and the
`FLEXTOOL_SLICE` env var. No real subprocess runs, so they are safe on Linux/Windows/macOS CI runners.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

import pytest

from flextool.gui.execution_manager import _memory_guard as em


@pytest.fixture(autouse=True)
def _clear_slice_cache():
    em._slice_probe_cache.clear()
    yield
    em._slice_probe_cache.clear()


def _fake_slice_probe(loaded: bool):
    """Return a `subprocess.run` mock that reports a slice as loaded/not."""
    payload = "LoadState=loaded\n" if loaded else "LoadState=not-found\n"

    def _run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=payload, stderr="")
    return _run


class TestLinuxBranch:
    def test_no_systemd_run_returns_unwrapped(self):
        with patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value=None), \
             patch.dict(em.os.environ, {}, clear=False):
            em.os.environ.pop("FLEXTOOL_SLICE", None)
            cmd = em.scope_command(["python", "-c", "x"])
        assert cmd == ["python", "-c", "x"]

    def test_no_slice(self):
        with patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value="/usr/bin/systemd-run"), \
             patch.dict(em.os.environ, {}, clear=False):
            em.os.environ.pop("FLEXTOOL_SLICE", None)
            cmd = em.scope_command(["python", "x.py"])
        assert cmd == [
            "systemd-run", "--user", "--scope", "--quiet",
            "--", "python", "x.py",
        ]

    def test_slice_loaded_is_appended(self):
        with patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value="/usr/bin/systemd-run"), \
             patch.object(em.subprocess, "run", side_effect=_fake_slice_probe(True)), \
             patch.dict(em.os.environ, {"FLEXTOOL_SLICE": "heavy.slice"}):
            cmd = em.scope_command(["python", "x.py"])
        assert "--slice=heavy.slice" in cmd
        # slice flag must appear before the -- separator
        assert cmd.index("--slice=heavy.slice") < cmd.index("--")

    def test_slice_not_loaded_is_skipped(self, caplog):
        with caplog.at_level("WARNING", logger=em.logger.name), \
             patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value="/usr/bin/systemd-run"), \
             patch.object(em.subprocess, "run", side_effect=_fake_slice_probe(False)), \
             patch.dict(em.os.environ, {"FLEXTOOL_SLICE": "missing.slice"}):
            cmd = em.scope_command(["python", "x.py"])
        assert not any(arg.startswith("--slice=") for arg in cmd)
        assert any("missing.slice" in r.message for r in caplog.records)

    def test_slice_probe_is_cached(self):
        calls = []

        def _counting_run(cmd, **kwargs):
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout="LoadState=loaded\n", stderr="")

        with patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value="/usr/bin/systemd-run"), \
             patch.object(em.subprocess, "run", side_effect=_counting_run), \
             patch.dict(em.os.environ, {"FLEXTOOL_SLICE": "heavy.slice"}):
            em.scope_command(["a"])
            em.scope_command(["b"])
            em.scope_command(["c"])
        assert len(calls) == 1, "slice probe should be cached per-process"

    def test_slice_probe_systemctl_missing_treated_as_not_loaded(self):
        with patch.object(em.sys, "platform", "linux"), \
             patch.object(em.shutil, "which", return_value="/usr/bin/systemd-run"), \
             patch.object(em.subprocess, "run", side_effect=FileNotFoundError), \
             patch.dict(em.os.environ, {"FLEXTOOL_SLICE": "heavy.slice"}):
            cmd = em.scope_command(["python", "x.py"])
        assert not any(arg.startswith("--slice=") for arg in cmd)


class TestUnknownPlatform:
    def test_returns_unwrapped(self):
        with patch.object(em.sys, "platform", "freebsd"):
            cmd = em.scope_command(["python", "x.py"])
        assert cmd == ["python", "x.py"]


class TestWindowsAndMacos:
    """No OS-level wrapping: the command runs as it is."""

    @pytest.mark.parametrize("platform", ["win32", "darwin"])
    def test_command_unchanged(self, platform):
        with patch.object(em.sys, "platform", platform):
            cmd = em.scope_command(["python", "x.py"])
        assert cmd == ["python", "x.py"]
