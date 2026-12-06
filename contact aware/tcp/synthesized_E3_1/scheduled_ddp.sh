#!/bin/bash

set -e
set -o pipefail

cd "$HOME/experiments_grid/contact_aware_sched/synthesized_E3_1"

echo "Reservation: $OAR_JOB_ID"
echo "Starting setup: $(date)"

E2_CONFIRM_NETWORK=1 ./setup.sh

echo "Starting DDP experiments: $(date)"

E3_TCP_MONITOR=1 \
E3_TCP_SAMPLE_INTERVAL_MS=100 \
E3_TCP_NSTAT_INTERVAL_MS=1000 \
E2_CONFIRM_SHARED_TC=1 \
E2_COMM_TIMEOUT=900 \
E3_GRANT_MAX_OPS=128 \
E3_NCCL_ESTIMATOR=adaptive_v1 \
E3_MIN_TRANSFER_S=0.1 \
E3_MARGIN_S=2 \
E3_EVAL_STEPS=352 \
MAX_SECONDS=18000 \
MAX_EPOCHS=100 \
AUTO_REPETITION=R03 \
./ddp/auto.sh

echo "Experiments finished: $(date)"
