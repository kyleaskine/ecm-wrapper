# shellcheck shell=bash
# Sourced by the batch scripts. Resolve an explicit relative interpreter path
# before changing directories so it stays relative to the caller.
if [[ ${PYTHON:-} == */* && $PYTHON != /* ]]; then
    PYTHON="$PWD/$PYTHON"
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || return 1

if [[ -z ${PYTHON:-} ]]; then
    if [[ -x .venv/bin/python ]]; then
        PYTHON=.venv/bin/python
    else
        PYTHON=python3
    fi
fi

if ! command -v -- "$PYTHON" >/dev/null; then
    echo "Cannot find the Python interpreter '$PYTHON'. Check PYTHON or PATH." >&2
    return 1
fi
