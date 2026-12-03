# Gossip — E3_1

Use `METHOD=gossip8 CASE=off ./run.sh` and `METHOD=gossip8 CASE=aware ./run.sh`, then the two gossip64 runs. Send admission stays every H steps. A background sender may wait for predicted peer contact; local SGD continues, and the bounded outbox can skip snapshots.

## TCP Gossip (new, optional)

The original Gloo implementation in `train.py` is unchanged and remains the
default for manual `gossip/run.sh` calls. Explicitly select
`E3_GOSSIP_TRANSPORT=tcp` to use `../gossip_tcp_train.py` and the shared v2
TCP frame transport. No distributed process group remains active during
training (Gloo is used only to initialize identical models before replay).
OFF and AWARE share FP32 full-model snapshots, H=8/64, 0.5 mixing,
one active send plus one queued snapshot, two received snapshots, and skip
new snapshots when the outgoing queue is full. AWARE uses local forward and
reverse contact-plan credits; OFF does not gate on contacts. Reception is
independent of local training progress. No global training barrier.

Both stop local SGD at 100 epochs or the 10800-second budget, whichever
comes first. Initial validation is step 0, then every 128 steps and on
normal completion. Each model is validated locally; the summary's
time-to-accuracy is rank 0, with per-rank and matched-step aggregate
figures also provided. Shutdown-only markers keep receivers alive until
all trainers finish; pending/partially transmitted snapshots may be
cancelled, never applied incompletely. Actual connection failures before
normal shutdown fail the run; no reconnect/restart protocol yet.

```bash
# From synthesized_E3_1, inside a prepared reservation:
python3 -m unittest discover -s tests -p test_gossip_tcp.py -v
AUTO_DRY_RUN=1 ./gossip/auto.sh
# Recommended short pilot spanning the first outage at 300 s:
METHOD=gossip8 CASE=aware E3_GOSSIP_TRANSPORT=tcp MAX_SECONDS=900 \
  E2_COMM_TIMEOUT=1800 E2_CONFIRM_SHARED_TC=1 ./gossip/run.sh
# Four new TCP cases (default timeout 1800, 3 h / 100 epochs):
E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
# Optional old Gloo reference (not a matched validation policy):
AUTO_TRANSPORTS=gloo E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
```

The campaign checks metadata, trace, duration and transport profile and
preserves prior results. Use AUTO_RETRY_FAILED=1 to retry failed attempts,
AUTO_REPETITION=R02 for another repetition, AUTO_METHODS=gossip8 or gossip64,
and AUTO_MODES=off or aware. TCP verbosity defaults to sampled decisions
(E3_RING_VERBOSE=1); use 2 for a short verbose pilot.

Results are stored in gossip/results/ with a gossip_tcp_v1 or gloo_legacy
label. The TCP profile records frame-level ACK payload by predicted ring
connectivity, complete snapshot sends, queue skips/drops, model applies
and age. Acknowledged frames are not necessarily applied models. The
original Gloo results use an older validation policy and are contextual
references, not an isolated transport ablation. The new implementation
requires CPU protocol tests and GPU/traffic-control pilot verification.

## Native Gloo adaptive_v1

Native Gloo AWARE uses bidirectional contact intersections and a rolling comparable-regime send-duration quantile alongside the trace prediction. The default closing margin stays 15 s for a controlled comparison; use E3_GLOO_MARGIN_S=2 (or 1, .5) for sensitivity runs. E3_GLOO_MIN_TRANSFER_S=.05 replaces the legacy 3 s floor. Latest-only outbox replacement is enabled in BOTH OFF and AWARE for matching queue policy; AWARE also refreshes a deferred snapshot immediately before launch. H, model mixing and epoch validation remain unchanged. Set E3_GLOO_POLICY=legacy to restore legacy behavior or E3_GLOO_QUEUE_POLICY=fifo for queue ablation. Send completion is a host-side Gloo observation, not proof of TCP wire completion. No in-flight cancellation or fragmentation. The runner records all Gloo settings and auto.sh distinguishes campaigns. Example: AUTO_TRANSPORTS=gloo E3_GLOO_MARGIN_S=2 E2_CONFIRM_SHARED_TC=1 ./gossip/auto.sh
