#!/usr/bin/env bash
# Unattended geo30 DiLoCo-8 campaign on Grid'5000 (run on the fnancy frontend).
#
# Loop until every case of diloco/all_auto.sh is finished:
#   1. count remaining cases (all_auto.sh --dry-run, no reservation needed)
#   2. submit one deploy reservation (batch, equivalent to your oarsub -I line)
#        oarsub -q abaca -t deploy -l "{type='kavlan-local'}/vlan=1 +
#          {cluster='graffiti' AND host NOT IN ('graffiti-13...')}/host=4,walltime=12:00:00"
#      whose job runs setup.sh and then all_auto.sh (diloco/reserve_job.sh)
#   3. wait for the job to end (all_auto pauses itself when <5.25 h remain)
#   4. repeat; finally rebuild the comparison
#
# Usage:
#   bash diloco/auto_reserve.sh               # foreground (use inside tmux/screen)
#   bash diloco/auto_reserve.sh --background  # detached with nohup; log in auto_logs/reserve/
#   bash diloco/auto_reserve.sh --status      # show progress and the current job
#   touch auto_logs/reserve/STOP              # stop after the current job (never kills it)
#   bash diloco/auto_reserve.sh --dry-run     # print what would be submitted, submit nothing
#
# Every all_auto.sh / campaign variable (AUTO_REPETITION, MAX_SECONDS,
# ALL_AUTO_ONLY, E3_*, E2_*, ...) set when starting this script is forwarded
# to every job. Reservation knobs: QUEUE, WALLTIME, OAR_RESOURCES, OAR_JOB_NAME.
# Safety stops: AUTO_MAX_JOBS (default 8) reservations in total, and
# AUTO_MAX_NO_PROGRESS (default 2) consecutive jobs that finish no case.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
STATE="$ROOT/auto_logs/reserve"
mkdir -p "$STATE"

QUEUE="${QUEUE:-abaca}"
WALLTIME="${WALLTIME:-12:00:00}"
DEFAULT_RESOURCES="{type='kavlan-local'}/vlan=1 + {cluster='graffiti' AND host NOT IN ('graffiti-13.nancy.grid5000.fr')}/host=4,walltime=${WALLTIME}"
OAR_RESOURCES="${OAR_RESOURCES:-$DEFAULT_RESOURCES}"
OAR_JOB_NAME="${OAR_JOB_NAME:-e3_geo30_diloco8}"
AUTO_MAX_JOBS="${AUTO_MAX_JOBS:-8}"
AUTO_MAX_NO_PROGRESS="${AUTO_MAX_NO_PROGRESS:-2}"
POLL_S="${AUTO_POLL_S:-60}"
# Unattended runs on the shared-NIC network mode need the explicit confirmation
# the interactive commands used (see how_to.txt); override with 0 to refuse.
export E2_CONFIRM_SHARED_TC="${E2_CONFIRM_SHARED_TC:-1}"

log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee -a "$STATE/auto_reserve.log"; }

remaining_cases() {
  # NEXT lines = cases still to run (failed ones too, AUTO_RETRY_FAILED=1).
  local out
  out="$(bash "$HERE/all_auto.sh" --dry-run 2>&1)" || { echo "$out" >&2; return 1; }
  grep -c '^NEXT ' <<<"$out" || true
}

job_state() {  # prints Waiting/Launching/Running/Finishing/Terminated/Error/... or empty
  oarstat -s -j "$1" 2>/dev/null | awk -F': ' 'NF>1{print $2; exit}'
}

current_job() { [[ -s "$STATE/current_job" ]] && cat "$STATE/current_job" || true; }

case "${1:-}" in
  --status)
    echo "Remaining cases: $(remaining_cases)"
    job="$(current_job)"
    if [[ -n "$job" ]];then echo "Current job: $job ($(job_state "$job"))";else echo 'No job running.';fi
    [[ -f "$STATE/pid" ]] && kill -0 "$(cat "$STATE/pid")" 2>/dev/null && echo "Loop running (pid $(cat "$STATE/pid"))"
    [[ -f "$STATE/STOP" ]] && echo 'STOP requested'
    ls -1t "$STATE"/job_*.json 2>/dev/null | head -5 | xargs -r cat
    exit 0;;
  --background)
    shift
    nohup bash "$0" "$@" >>"$STATE/auto_reserve.nohup.log" 2>&1 &
    echo "Started in background (pid $!). Follow: tail -f $STATE/auto_reserve.log"
    exit 0;;
esac
DRY=0;[[ "${1:-}" == --dry-run ]] && DRY=1

[[ "$(hostname -s)" == fnancy || $DRY == 1 ]] || { echo 'Run on the fnancy frontend' >&2; exit 2; }
[[ -z "${OAR_JOB_ID:-}" ]] || { echo 'Run from a plain frontend shell, not inside a reservation' >&2; exit 2; }
exec 9>"$STATE/lock"
flock -n 9 || { echo "Another auto_reserve.sh is running ($(cat "$STATE/pid" 2>/dev/null))" >&2; exit 2; }
echo $$ > "$STATE/pid"
rm -f "$STATE/STOP"

# Freeze the caller's experiment settings for the jobs (OAR does not pass env).
ENV_FILE="$STATE/job_env.sh"
{
  echo "# generated $(date -u +%FT%TZ) by auto_reserve.sh"
  while IFS= read -r name;do
    printf 'export %s=%q\n' "$name" "${!name}"
  done < <(compgen -e | grep -E '^(AUTO_|ALL_AUTO_|E2_|E3_|TRACE_|MAX_SECONDS$|DATASET$|NETWORK_MODE$|ENVIRONMENT$|TORCH_INDEX_URL$|MAX_EPOCHS$|LR_SCHEDULE_EPOCHS$|WARMUP_EPOCHS$|LEARNING_RATE$|MIN_LEARNING_RATE$)' | sort)
} > "$ENV_FILE"

jobs_submitted=0;no_progress=0
while true;do
  left="$(remaining_cases)" || { log 'ERROR: could not plan the campaign (see above)'; exit 1; }
  if (( left == 0 ));then
    log 'All planned cases are finished.'
    bash "$HERE/all_auto.sh" --compare-only 2>&1 | tee -a "$STATE/auto_reserve.log"
    rm -f "$STATE/current_job"
    exit 0
  fi
  [[ -f "$STATE/STOP" ]] && { log "STOP file found; $left case(s) left."; exit 0; }
  if (( jobs_submitted >= AUTO_MAX_JOBS ));then
    log "Reached AUTO_MAX_JOBS=$AUTO_MAX_JOBS with $left case(s) left; stopping."; exit 1
  fi
  if (( no_progress >= AUTO_MAX_NO_PROGRESS ));then
    log "$no_progress consecutive jobs finished no case; stopping. Inspect $STATE/oar_*.out"; exit 1
  fi
  cmd=(oarsub -q "$QUEUE" -t deploy -n "$OAR_JOB_NAME" -l "$OAR_RESOURCES"
       -O "$STATE/oar_%jobid%.out" -E "$STATE/oar_%jobid%.err"
       "bash $HERE/reserve_job.sh $ENV_FILE $STATE")
  log "$left case(s) left; submitting reservation $((jobs_submitted+1))"
  log "$(printf '%q ' "${cmd[@]}")"
  if (( DRY ));then echo 'Dry run: nothing submitted.'; exit 0; fi
  out="$("${cmd[@]}" 2>&1)" || { log "oarsub failed: $out"; exit 1; }
  job="$(sed -n 's/^OAR_JOB_ID=//p' <<<"$out" | tail -1)"
  [[ -n "$job" ]] || { log "Could not parse job id from: $out"; exit 1; }
  echo "$job" > "$STATE/current_job"
  jobs_submitted=$((jobs_submitted+1))
  log "Submitted job $job; output in $STATE/oar_${job}.out"
  last=''
  while true;do
    state="$(job_state "$job")"
    [[ "$state" != "$last" ]] && log "job $job: ${state:-gone}"
    last="$state"
    case "$state" in Terminated|Error|'') break;; esac
    sleep "$POLL_S"
  done
  result="$(cat "$STATE/job_${job}.json" 2>/dev/null || echo '{"stage":"unknown"}')"
  log "job $job ended: $result"
  after="$(remaining_cases)" || after="$left"
  if (( after < left ));then no_progress=0;else no_progress=$((no_progress+1));fi
  log "cases left: $left -> $after"
  rm -f "$STATE/current_job"
done
