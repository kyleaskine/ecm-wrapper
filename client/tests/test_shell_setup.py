"""Exercise the Python selection paths without installing or running the client."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


CLIENT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.name != "posix", reason="Bash launchers")


@pytest.mark.parametrize("minor", [9, 10])
def test_cloud_python_preflight(tmp_path, minor):
    # Only Python and a git placeholder are discoverable. Leave stdin closed
    # so even a supported version stops at the first interactive prompt.
    (tmp_path / "python3").symlink_to(sys.executable)
    (tmp_path / "git").symlink_to(sys.executable)
    # Simulate a complete install even on systems with a separate venv package.
    (tmp_path / "venv.py").touch()
    (tmp_path / "ensurepip.py").touch()
    (tmp_path / "sitecustomize.py").write_text(
        f"import sys\nsys.version_info = (3, {minor}, 0)\nsys.version = '3.{minor}.0'\n"
    )
    result = subprocess.run(
        ["/bin/bash", CLIENT.parent / "setup_cloud.sh"],
        cwd=tmp_path,
        env={"PATH": str(tmp_path), "HOME": str(tmp_path), "PYTHONPATH": str(tmp_path)},
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=10,
    )
    if minor == 9:
        assert result.returncode != 0
        assert "requires Python 3.10+" in result.stderr
        assert "3.9.0" in result.stderr
        assert "Dependencies ready" not in result.stdout
    else:
        assert "Dependencies ready" in result.stdout, result.stderr


@pytest.mark.parametrize("launcher", ["run_batch.sh", "run_pm1_batch.sh"])
@pytest.mark.parametrize("choice", ["system", "venv", "override"])
def test_batch_interpreter(tmp_path, launcher, choice):
    client = tmp_path / "client with spaces"
    scripts = client / "scripts"
    scripts.mkdir(parents=True)
    for name in (launcher, "client_env.sh"):
        shutil.copy(CLIENT / "scripts" / name, scripts)
    (client / "data").mkdir()
    for name in ("numbers.txt", "numbers.txt.pm1"):
        (client / "data" / name).write_text("placeholder\n")

    env = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    interpreters = {"system": tmp_path / "python3"}
    if choice != "system":
        interpreters["venv"] = client / ".venv/bin/python"
    if choice == "override":
        env["PYTHON"] = "./custom python"
        interpreters["override"] = tmp_path / "custom python"
    for label, path in interpreters.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"#!/bin/bash\necho {label} >> selected\n")
        path.chmod(0o755)

    subprocess.run(
        ["/bin/bash", scripts / launcher], cwd=tmp_path, env=env,
        check=True, timeout=10, capture_output=True,
    )
    assert (client / "selected").read_text().splitlines() == [choice]
