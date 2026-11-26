#!/bin/sh
set -eu
exec python3 /opt/qzb/src/platform_entry.py predict --input "${1:-/input}" --output "${2:-/output}"
