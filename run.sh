#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python launch_app.py "$@"
fi
if ! command -v python3 >/dev/null 2>&1; then
    echo "Install Python 3.11 or newer, then run this launcher again." >&2
    exit 1
fi
exec python3 launch_app.py "$@"
