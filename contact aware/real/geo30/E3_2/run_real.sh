#!/usr/bin/env bash
# E3_2 orbital-derived plans, selectable orbital plans, aligned to first contact.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
: "${TRACE_SET:=geo30}"
: "${TRACE_HOURS:=6}"
case "$TRACE_SET" in set1|set2|set3|geo13|geo30|geo45|geo61|fq23|fq27|fq40|fq53|fq56|fq85) ;; *) echo 'TRACE_SET must be one of set1, set2, set3, geo13, geo30, geo45, geo61, fq23, fq27, fq40, fq53, fq56, fq85' >&2;exit 2;; esac
case "$TRACE_HOURS" in 3|6|9) ;; *) echo 'TRACE_HOURS must be 3, 6, or 9' >&2;exit 2;; esac
: "${METHOD:=gossip64}"
: "${CASE:=aware}"
: "${DATASET:=cifar100}"
: "${MAX_SECONDS:=$((TRACE_HOURS*3600))}"
: "${TC_APPLY:=0}"
: "${E3_NCCL_TOPOLOGY:=ring_strict}"
# Match the E3_1 DiLoCo R03 profile, with K128 and extended contact timeout.
case "$METHOD" in
  diloco8|diloco64)
    : "${E3_GRANT_MAX_OPS:=128}"
    : "${E3_EVAL_STEPS:=128}"
    : "${E2_COMM_TIMEOUT:=2700}"
    export E3_GRANT_MAX_OPS E3_EVAL_STEPS E2_COMM_TIMEOUT ;;
esac
export TRACE_SET TRACE_HOURS METHOD CASE DATASET MAX_SECONDS TC_APPLY E3_NCCL_TOPOLOGY
TRACE="$(python3 "$HERE/plan_config.py" --set "$TRACE_SET" --hours "$TRACE_HOURS")"
[[ -r "$TRACE" ]] || { echo "ERROR: trace not found: $TRACE" >&2;exit 2; }
if [[ "${DRY_RUN:-0}" == 1 ]];then
    exec python3 "$HERE/dry_run.py" --set "$TRACE_SET" --hours "$TRACE_HOURS"
fi
[[ -n "${OAR_JOB_ID:-}" ]] || { echo "ERROR: use an OAR GPU reservation or DRY_RUN=1" >&2;exit 2; }
if [[ "$TC_APPLY" == 1 ]];then
    [[ "${E2_CONFIRM_SHAPING:-0}" == 1 ]] || { echo "ERROR: set E2_CONFIRM_SHAPING=1" >&2;exit 2; }
fi
printf 'E3_2: SET=%s HOURS=%s METHOD=%s CASE=%s duration=%s TC_APPLY=%s trace=%s\n' "$TRACE_SET" "$TRACE_HOURS" "$METHOD" "$CASE" "$MAX_SECONDS" "$TC_APPLY" "$TRACE"
exec "$HERE/run_tech.sh" --trace "$TRACE" "$@"
