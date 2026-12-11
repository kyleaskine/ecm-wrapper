"""Shared pytest fixtures for the client tests."""
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _isolated_tempdir(tmp_path, monkeypatch):
    """Keep test output (e.g. fake stage 2 logs in <tmp>/ecm_stage2_logs) out
    of the real temp dir, where it would mix with logs from real runs."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


@pytest.fixture(autouse=True)
def _gmp_ecm_without_param4(monkeypatch):
    """Tests run against fake wrappers (Mock binary paths): simulate a GMP-ECM
    build without -param 4 unless a test patches gpu_param4_supported itself,
    rather than probing `ecm -h` on whatever path the fake carries."""
    from lib import ecm_command
    monkeypatch.setattr(ecm_command, "gpu_param4_supported", lambda ecm_path: False)
