#!/usr/bin/env bash
# Offline, no OAR, no GPU use, no privileged traffic control.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$HERE/dry_run.py" "$@"
