#!/usr/bin/env bash
set -euo pipefail
# Run from a complete clone of orbital_data_centers_results (with Git LFS hydrated).
# Output directory optional; scans raw TCP socket states unless disabled.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${1:-$HERE/output}"
python3 "$HERE/build.py" "$OUT"
