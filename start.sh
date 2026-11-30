#!/bin/sh
# Start ContextIQ on macOS or Linux. Extra options are passed to run.py.
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null 2>&1; then
    echo "python3 was not found. Install Python 3.9 or newer." >&2
    exit 1
fi
exec python3 run.py "$@"
