#!/usr/bin/env bash
# Wrapper: ./restore.sh [Job/In/024.jpg] [options]   (./restore.sh --help for all options)
PY="${VENV:-$HOME/.venvs/photorepair}/bin/python"
if [ ! -x "$PY" ]; then
    echo "Python environment not found at ${VENV:-$HOME/.venvs/photorepair}. Run ./setup.sh first." >&2
    exit 1
fi
export OPENCV_LOG_LEVEL="${OPENCV_LOG_LEVEL:-ERROR}"
exec "$PY" -W ignore "$(dirname "$0")/restore.py" "$@"
