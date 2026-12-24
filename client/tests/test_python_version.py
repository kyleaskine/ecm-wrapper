"""The recommended Python version must not become a runtime requirement."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lib.python_version import check_python_version


@pytest.mark.parametrize("minor", [9, 10])
def test_legacy_interpreters_warn_and_continue(monkeypatch, capsys, minor):
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    check_python_version()

    output = capsys.readouterr()
    assert not output.out
    assert f"Python 3.{minor}" in output.err
    assert "3.11" in output.err


@pytest.mark.parametrize("minor", [11, 12, 14])
def test_supported_interpreters_are_quiet(monkeypatch, capsys, minor):
    monkeypatch.setattr(sys, "version_info", (3, minor, 0))
    check_python_version()
    assert capsys.readouterr() == ("", "")


def test_existing_minimum_is_preserved(monkeypatch, capsys):
    monkeypatch.setattr(sys, "version_info", (3, 8, 20))
    with pytest.raises(SystemExit) as error:
        check_python_version()
    assert error.value.code == 1
    assert "3.9+" in capsys.readouterr().err
