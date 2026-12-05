#!/usr/bin/env bash
# Wrapper: ./restore.sh Job/In/024.jpg [Job/Out] [options]
export OPENCV_LOG_LEVEL="${OPENCV_LOG_LEVEL:-ERROR}"
exec "${VENV:-$HOME/.venvs/photorepair}/bin/python" -W ignore "$(dirname "$0")/restore.py" "$@"
