#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")"
python3 tcp_monitor.py --test
if [[ "${1:-}" == "--local" ]]; then exit 0; fi
python3 - <<'PY'
from remote import read_state,ssh
from pathlib import Path
import shlex
from deployment import guard_idle
nodes=read_state()['nodes']
guard_idle([n['host'] for n in nodes])
script=Path('tcp_monitor.py').resolve()
for n in nodes:
    print(n['host'],ssh(n['host'],shlex.join(['python3',str(script),'--test']),timeout=45))
PY
if [[ "${1:-}" == "--train-ddp" ]]; then
    AUTO_METHODS=ddp AUTO_MODES="off aware" MAX_SECONDS=120 DATASET=synthetic E3_TCP_MONITOR=1 E3_EVAL_STEPS=128 E3_NCCL_ESTIMATOR=adaptive_v1 TC_APPLY="${TC_APPLY:-0}" AUTO_REPETITION=R999 ./ddp/auto.sh
elif [[ "${1:-}" == "--train" ]]; then
    AUTO_METHODS=diloco8 AUTO_MODES=off MAX_SECONDS=120 DATASET=synthetic E3_TCP_MONITOR=1 E3_EVAL_STEPS=128 E3_NCCL_ESTIMATOR=adaptive_v1 TC_APPLY="${TC_APPLY:-0}" AUTO_REPETITION=R999 ./diloco/auto.sh
fi
