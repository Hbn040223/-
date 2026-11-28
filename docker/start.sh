#!/bin/sh
set -eu
script_dir=$(CDPATH= cd -P "$(dirname "$0")" && pwd -P)
exec python3 "$script_dir/../src/platform_entry.py" predict --input "${1:-/input}" --output "${2:-/output}"
