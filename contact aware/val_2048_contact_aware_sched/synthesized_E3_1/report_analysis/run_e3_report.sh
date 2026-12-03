#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE"
if test "$#" -gt 0; then OUT="$1"; fi
python3 "$HERE/e3_report_metrics.py" "$OUT"
