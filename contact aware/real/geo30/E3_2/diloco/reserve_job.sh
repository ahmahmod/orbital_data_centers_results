#!/usr/bin/env bash
# Body of ONE unattended OAR deploy job, submitted by auto_reserve.sh.
# For -t deploy jobs OAR runs this script on the site frontend with
# OAR_JOB_ID / OAR_NODEFILE set: deploy + configure (setup.sh), then run
# the remaining geo30 DiLoCo-8 cases (all_auto.sh), which PAUSEs (exit 3)
# when the reservation cannot fit another full case. Exit code and a small
# result file tell auto_reserve.sh what happened.
#   usage: reserve_job.sh ENV_FILE RESULT_DIR
set -uo pipefail
ENV_FILE="${1:?env file}"
RESULT_DIR="${2:?result dir}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
# OAR batch jobs do not inherit the submitting shell's environment.
# shellcheck disable=SC1090
source "$ENV_FILE"
JOB="${OAR_JOB_ID:?not inside an OAR job}"
RESULT="$RESULT_DIR/job_${JOB}.json"
started=$(date +%s)
write_result() {  # stage rc
  printf '{"job":"%s","stage":"%s","rc":%s,"started":%s,"ended":%s}\n' \
    "$JOB" "$1" "$2" "$started" "$(date +%s)" > "$RESULT"
}
trap 'write_result interrupted 143; exit 143' TERM INT

echo "=== $(date -u +%FT%TZ) job $JOB on $(hostname) ==="
sort -u "${OAR_NODEFILE:-${OAR_NODE_FILE:-${OAR_FILE_NODES:-/dev/null}}}"
cd "$ROOT"

echo "=== setup.sh ==="
E2_CONFIRM_NETWORK=1 bash "$ROOT/setup.sh"
rc=$?
if (( rc )); then
  echo "SETUP FAILED ($rc); releasing reservation" >&2
  write_result setup "$rc"
  exit 10
fi

echo "=== all_auto.sh ==="
bash "$HERE/all_auto.sh"
rc=$?
write_result campaign "$rc"
echo "=== $(date -u +%FT%TZ) all_auto.sh exit $rc; job ends, nodes released ==="
exit "$rc"
