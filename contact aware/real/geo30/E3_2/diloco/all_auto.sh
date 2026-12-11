#!/usr/bin/env bash
# geo30 DiLoCo-8 adaptive-control campaign: five cases, run sequentially.
#
#   1. off           reactive baseline (no contact plan)
#   2. aware         native AWARE: contact batch grants, adaptive_v1 K estimator
#   3. aware_hier    AWARE + E3_HIERARCHICAL=1 (plane-aware two-level DiLoCo)
#   4. aware_ah      AWARE + E3_ADAPTIVE_H=1   (train through outages)
#   5. aware_both    AWARE + both
#
# Usage (inside a prepared OAR reservation, after setup.sh):
#   bash diloco/all_auto.sh --dry-run     # plan only: shows NEXT/SKIP per case
#   bash diloco/all_auto.sh               # run; re-run in the next reservation to resume
#   bash diloco/all_auto.sh --compare-only  # rebuild the comparison from finished runs
#   bash diloco/auto_reserve.sh           # unattended: reserve, setup, run, repeat
#
# Resumable: every case has its own campaign identity; finished cases are
# skipped, failed ones retried (AUTO_RETRY_FAILED=1). When the reservation
# has too little time left for the next case the campaign PAUSEs (exit 3):
# start a new reservation and run the same command again.
# Budget: each case needs MAX_SECONDS + AUTO_START_BUFFER_S + E2_SHUTDOWN_GRACE
# (default 15000+2400+300 s = 4.9 h), i.e. about 25 h for all five.
# Override any default from the environment, e.g. AUTO_REPETITION=R02.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"

export TRACE_SET="${TRACE_SET:-geo30}"
export TRACE_HOURS="${TRACE_HOURS:-9}"           # 9 h aligned geo30 trace
export MAX_SECONDS="${MAX_SECONDS:-15000}"
export E2_COMM_TIMEOUT="${E2_COMM_TIMEOUT:-5000}"
export AUTO_METHODS="${AUTO_METHODS:-diloco8}"
export AUTO_REPETITION="${AUTO_REPETITION:-R01}"
export AUTO_RETRY_FAILED="${AUTO_RETRY_FAILED:-1}"
export TC_APPLY="${TC_APPLY:-1}"
export E2_CONFIRM_SHAPING="${E2_CONFIRM_SHAPING:-1}"
export E2_CONFIRM_SHARED_TC="${E2_CONFIRM_SHARED_TC:-1}"
export E3_TCP_RETRIES2="${E3_TCP_RETRIES2:-auto}"
# Same DiLoCo profile for every case (campaign.py defaults, pinned here so the
# five identities cannot drift apart): K<=1024 grants, validation every 128 steps.
export E3_GRANT_MAX_OPS="${E3_GRANT_MAX_OPS:-1024}"
export E3_EVAL_STEPS="${E3_EVAL_STEPS:-128}"
export E3_NCCL_ESTIMATOR="${E3_NCCL_ESTIMATOR:-adaptive_v1}"

# name | AUTO_MODES | E3_HIERARCHICAL | E3_ADAPTIVE_H
CASES=(
  "off|off|0|0"
  "aware|aware|0|0"
  "aware_hier|aware|1|0"
  "aware_ah|aware|0|1"
  "aware_both|aware|1|1"
)
ONLY="${ALL_AUTO_ONLY:-}"   # optional subset, e.g. ALL_AUTO_ONLY="aware_ah aware_both"

DRY=0;COMPARE_ONLY=0;ARGS=()
for arg in "$@";do
  case "$arg" in
    --dry-run) DRY=1;ARGS+=("$arg");;
    --compare-only) COMPARE_ONLY=1;;   # no reservation needed: just (re)build the comparison
    *) ARGS+=("$arg");;
  esac
done
LOG_DIR="$ROOT/auto_logs";mkdir -p "$LOG_DIR"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
echo "geo30 DiLoCo-8 campaign: TRACE_SET=$TRACE_SET HOURS=$TRACE_HOURS MAX_SECONDS=$MAX_SECONDS REP=$AUTO_REPETITION dry_run=$DRY"

FAILED=()
for spec in "${CASES[@]}";do
  (( COMPARE_ONLY )) && break
  IFS='|' read -r name modes hier ah <<<"$spec"
  if [[ -n "$ONLY" && " $ONLY " != *" $name "* ]];then continue;fi
  echo
  echo "################ CASE $name (modes=$modes hierarchical=$hier adaptive_h=$ah) ################"
  set +e
  # Pin every extension flag per case so nothing leaks in from the caller.
  env AUTO_MODES="$modes" E3_HIERARCHICAL="$hier" E3_ADAPTIVE_H="$ah" E3_HIERARCHICAL_IN_OFF=0 \
      python3 "$ROOT/campaign.py" diloco "${ARGS[@]}" 2>&1 | tee -a "$LOG_DIR/all_auto_${STAMP}.log"
  rc=${PIPESTATUS[0]}
  set -e
  case "$rc" in
    0) echo "CASE $name: done (or already complete)";;
    3) echo "CASE $name: PAUSED - not enough reservation time left."
       echo "Start a new reservation and run the same command again to resume."
       exit 3;;
    1) echo "CASE $name: FAILED (raw results preserved); continuing with next case" >&2
       FAILED+=("$name");;
    *) echo "CASE $name: stopped (exit $rc); not starting further cases" >&2
       exit "$rc";;
  esac
done

(( DRY )) && { echo; echo "Dry run complete."; exit 0; }

# All cases attempted: compare whichever finished successfully.
echo
echo "################ COMPARISON ################"
RUNS="$(env -u ALL_AUTO_ONLY python3 - "$ROOT" <<'PY'
import os, sys
sys.path.insert(0, sys.argv[1])
from pathlib import Path
import campaign
found = []
for modes, hier, ah in (('off', '0', '0'), ('aware', '0', '0'), ('aware', '1', '0'),
                        ('aware', '0', '1'), ('aware', '1', '1')):
    src = dict(os.environ, AUTO_MODES=modes, E3_HIERARCHICAL=hier, E3_ADAPTIVE_H=ah,
               E3_HIERARCHICAL_IN_OFF='0')
    env, methods, mode_list, trace, sha = campaign.configuration('diloco', src)
    for m in methods:
        wanted = campaign.expected_config(m, modes, env, sha)
        hit = campaign.existing(Path(sys.argv[1]) / 'diloco' / 'results', m, modes, env, wanted)
        if hit and hit.endswith(' (success)'):
            found.append(hit[:-len(' (success)')])
print('\n'.join(found))
PY
)"
COUNT="$(grep -c . <<<"$RUNS" || true)"
if (( COUNT >= 2 ));then
  OUT="$HERE/comparisons/geo30_diloco8_${AUTO_REPETITION}_${MAX_SECONDS}s"
  # shellcheck disable=SC2086
  python3 "$ROOT/compare_runs.py" $RUNS --out "$OUT" || echo "WARNING: comparison failed" >&2
  echo "Comparison of $COUNT successful runs: $OUT"
else
  echo "Fewer than two successful runs; no comparison yet."
fi
if (( ${#FAILED[@]} ));then
  echo "Failed cases: ${FAILED[*]} (re-run this script to retry them)" >&2
  exit 1
fi
