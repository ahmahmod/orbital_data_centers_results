# TCP monitoring

DiLoCo and DDP default to enabled socket diagnostics; Gossip is unchanged. No eBPF.
Use E3_TCP_MONITOR=0 to disable; E3_TCP_SAMPLE_INTERVAL_MS=100 and E3_TCP_NSTAT_INTERVAL_MS=1000 are defaults. Configuration participates in campaign matching. The monitor samples before readiness and until before NCCL group destruction, writes to node-local storage, and exports at cleanup. No additional collectives.

Scope is trainer-owned established peer sockets excluding the master port. NCCL bootstrap/control sockets can remain. Verify NET/Socket in NCCL logs. TCP bytes are payload, not Ethernet on-wire bytes. Missing sockets, closure, sampling boundaries and resets can omit counters. RTO/backoff/cwnd are samples, not timer-expiration events. nstat is namespace-wide. Recovery uses actual joint directional reopening and sampled ACK progress for pending data. No recovery estimate for unexposed idle flows.

Tests: bash tcp_test.sh --local (no reservation); bash tcp_test.sh (prepared reservation, all workers); bash tcp_test.sh --train (120s synthetic DiLoCo8 OFF, no shaping by default, R999 test repetition). Loopback checks ownership, byte progress and parser visibility, not retransmissions or overhead. A controlled outage pilot is needed before publication.

Production: E2_CONFIRM_SHARED_TC=1 E2_COMM_TIMEOUT=900 E3_GRANT_MAX_OPS=32 E3_NCCL_ESTIMATOR=adaptive_v1 E3_EVAL_STEPS=128 ./diloco/auto.sh

Only plots 01/02/03/20/21/22/23 are generated automatically; raw/derived E2/E3 CSV/JSON are preserved. TCP analysis runs after training; optional offline plots: python3 tcp_plot.py --off OFF_RUN --aware AWARE_RUN --out tcp_comparison. Compare equal progress, same hardware and repeated successful runs.

## DDP parity
DDP AWARE uses the same rank-0 READY/PREPARE/ACK/GRANT/DRAIN protocol and adaptive K estimator as DiLoCo. H=1 remains fixed: every DDP step runs the native bucketed NCCL reducer. K counts authorized training steps, not gradient accumulation. The estimator measures input/forward/optimizer time separately from the entire backward (which overlaps computation and NCCL), uses the worst rank's rolling quantiles, the analytical transfer floor and the full-step observation as a safety bound. The first DDP operation needs a full step budget. The legacy estimator and DiLoCo policy are unchanged. The DDP AWARE config records ddp_adaptive_timing to prevent matching earlier adaptive_v1 results. Backward duration is not pure network transfer; TCP interval totals may be absent for short DDP operations at 100 ms sampling, not zero.

DDP smoke test: bash tcp_test.sh --train-ddp (OFF and AWARE, synthetic, 120 s each, R999, no shaping by default). For production: E3_TCP_MONITOR=1 E2_CONFIRM_SHARED_TC=1 E2_COMM_TIMEOUT=900 E3_GRANT_MAX_OPS=32 E3_NCCL_ESTIMATOR=adaptive_v1 E3_EVAL_STEPS=128 ./ddp/auto.sh. Results under ddp/results; same raw measurements, analysis and seven training plots as DiLoCo. TCP plots remain optional via tcp_plot.py.
