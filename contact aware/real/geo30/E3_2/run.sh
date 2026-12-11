#!/usr/bin/env bash
# Launch E2 only after GPU, Python and reservation verification.
set -Eeuo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
export E2_REMOTE_MODE=deploy
: "${METHOD:=ddp}"
: "${DATASET:=cifar100}"
: "${MAX_SECONDS:=180}"
: "${STARTUP_LEAD:=150}"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
export E2_PYTHON="${E2_PYTHON:-$REPO_ROOT/.venv/bin/python}"
[[ -n "${OAR_JOB_ID:-}" ]] || { echo 'ERROR: Run inside active OAR reservation' >&2;exit 2; }
[[ -f "$HERE/kavlan_state.json" ]] || { echo 'ERROR: Run E2_CONFIRM_NETWORK=1 ./setup.sh first' >&2;exit 2; }
[[ -x "$E2_PYTHON" ]] || { echo "ERROR: Missing shared environment: $E2_PYTHON; run E2_CONFIRM_NETWORK=1 ./setup.sh" >&2; exit 2; }
# Validate reservation and all host identities before contacting any worker.
MODE="$(python3 - <<'PY'
from remote import read_state
try:
    s=read_state()
    print(s.get('network_mode','kavlan'))
except Exception as exc:
    raise SystemExit(f'ERROR: {exc}; run E2_CONFIRM_NETWORK=1 DATASET=cifar100 ./setup.sh')
PY
)"
# Reservation-key migration and ownership checks, before any shaping.
echo "Checking SSH keys and worker/traffic-control state..."
python3 - <<'PY'
from remote import read_state, ssh
from deployment import guard_idle, failure_kind, check_key_errors
nodes=[n['host'] for n in read_state()['nodes']]
errors={}
for node in nodes:
    try:
        ssh(node,'hostname',timeout=25)
        print(f'PASS: SSH {node}',flush=True)
    except Exception as exc:
        errors[node]={'error':str(exc)}
        print(f'FAIL: {node}: {failure_kind(str(exc))}: {exc}',flush=True)
check_key_errors(errors)
if errors:raise SystemExit('SSH preflight failed; run setup before training')
guard_idle(nodes)
print('PASS: all allocated workers idle; strict SSH keys available')
PY

# Do not enable root qdisc replacement without explicit informed confirmation.
ARGS=(--method "$METHOD" --max-seconds "$MAX_SECONDS" --dataset "$DATASET" --startup-lead "$STARTUP_LEAD" --python "$E2_PYTHON" --schedule-mode "${E3_SCHEDULE_MODE:-off}" --e3-margin-s "${E3_MARGIN_S:-15}" --e3-estimate-factor "${E3_ESTIMATE_FACTOR:-2}")
if [[ "${TC_APPLY:-0}" == 1 ]]; then
  [[ "${E2_CONFIRM_SHAPING:-0}" == 1 ]] || { echo 'ERROR: set E2_CONFIRM_SHAPING=1 before tc replay' >&2;exit 2; }
  if [[ "$MODE" == selective_tc ]]; then
    [[ "${E2_CONFIRM_SHARED_TC:-0}" == 1 ]] || { echo 'ERROR: selective_tc modifies MANAGEMENT NIC. Set E2_CONFIRM_SHARED_TC=1 after verifying recovery.' >&2;exit 2; }
  fi
  ARGS+=(--apply)
else
  echo 'DRY RUN: no tc qdisc changes; satellite trace is logged only.'
fi
exec python3 "$HERE/runner.py" "${ARGS[@]}" "$@"
