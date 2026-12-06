#!/usr/bin/env bash
# Run all native campaigns; stop if reservation is too short or a campaign fails.
set -Eeuo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
[[ "${AUTO_DRY_RUN:-0}" == 1 || "${E2_CONFIRM_ALL:-0}" == 1 ]] || { echo "Set E2_CONFIRM_ALL=1 after reserving sufficient walltime" >&2; exit 2; }
for family in ddp diloco gossip; do
  "$HERE/$family/auto.sh" "$@"
done
