"""Interpreter checks shared by the client and setup wizard."""

import sys


def check_python_version() -> None:
    """Keep manual installs working while recommending a supported interpreter."""
    major, minor, micro = sys.version_info[:3]
    if (major, minor) < (3, 9):
        print(
            f"Error: Python 3.9+ is required (you have Python {major}.{minor}.{micro})",
            file=sys.stderr,
        )
        sys.exit(1)
    if (major, minor) < (3, 11):
        print(
            f"Warning: Python {major}.{minor} no longer receives upstream security updates. "
            "We recommend Python 3.11 or newer.",
            file=sys.stderr,
        )
