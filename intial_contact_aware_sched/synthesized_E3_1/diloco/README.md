# DiLoCo — E3_1

Use `METHOD=diloco8 CASE=off ./run.sh` and `METHOD=diloco8 CASE=aware ./run.sh`; repeat for `diloco64`. Outer learning rate 0.3 and outer momentum 0.9 are preserved. This contribution defers outer synchronization without changing H or doing extra local optimizer steps during waiting.

## Automatic campaign

From the E3_1 directory, run `AUTO_DRY_RUN=1 ./diloco/auto.sh` to preview.
The default campaign now runs only native NCCL OFF for DiLoCo8 and DiLoCo64,
with the shaped trace, 100 epochs or 10800 seconds, and a 1800-second
communication timeout. Run `E2_CONFIRM_SHARED_TC=1 ./diloco/auto.sh` inside a
prepared reservation. Explicitly set `AUTO_TRANSPORTS=ring AUTO_MODES="off aware"`
for the custom TCP ring campaign, or `AUTO_TRANSPORTS="ring nccl" AUTO_MODES="off aware"`
for all eight cases. Set E2_COMM_TIMEOUT=900 to reproduce the earlier timeout.
The default 1800-second timeout matches the latest DiLoCo8 ring OFF sensitivity run;
record and report timeout differences when comparing with earlier 900-second runs.
Existing matching local result directories are preserved; the launcher does not
query the separate results repository. Failed matching attempts can be retried
with AUTO_RETRY_FAILED=1.
