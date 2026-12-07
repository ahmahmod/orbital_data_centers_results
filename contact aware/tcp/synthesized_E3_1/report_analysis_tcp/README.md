# E3_1 TCP DiLoCo report (matched R03)

This is the reproducible analysis for **DiLoCo H8 and H64, OFF/AWARE**, in `contact aware/tcp/synthesized_E3_1`. It intentionally excludes historical E3_1 results, unpaired R01, and pending DDP results.

## Run

From a local clone (with **Git LFS** files downloaded):

```bash
python3 -m pip install matplotlib
git lfs pull
bash "contact aware/tcp/synthesized_E3_1/report_analysis_tcp/run_report.sh"
```

By default, the script reads all **complete four-rank validation checkpoints**, checks successful 100-epoch completion and the common trace SHA-256, exports all numerical CSVs to `report_analysis_tcp/output/csv/`, and saves PNG + PDF plots to `output/`.

To skip scanning very large raw TCP socket-state CSVs while still generating retransmission, sent-byte, recovery, validation and 100-epoch figures:

```bash
E3_SCAN_TCP_SOCKET_STATES=0 bash "contact aware/tcp/synthesized_E3_1/report_analysis_tcp/run_report.sh"
```

## Metrics / source files

- `validation_aggregate.csv`: exact-step four-rank mean validation accuracy; thresholds 50/60/70%.
- `execution_status.json`: per-rank `finished_unix`; epoch completion = max worker finished time − configured `init_unix_s`. Mean rank completion is reported separately.
- `tcp_analysis/tcp_summary.json`: trainer-owned peer TCP socket **candidate** aggregate, including payload sent/ACKed, retransmitted bytes, retransmission counts, recovery observations and monitor coverage.
- `tcp_monitor/socket_stats_rank*.csv`: when Git-LFS hydrated, optional four-rank sampled backoff>0, mean RTO and cwnd. These are **sampled socket states**, not RTO timeout events.
- `e3_summary.json`: DiLoCo logical collective input, outage-overlap risk, deferral and coordination waiting.
- `traces/directed_trace_4workers.csv`: one-hour directed link activity and computed simultaneous verified NCCL ring/ACK contact intervals.

TCP counters aggregate four workers; dividing the four-rank aggregate by four gives a **per-worker mean**, not per-worker distribution. Sampled TCP payload is not equivalent to physical Ethernet wire bytes. NCCL bootstrap/control sockets can remain in the owned-socket set. Outage overlap is a risk metric, not a confirmed failure. E1 continuous runs differ in some experimental conditions and are compared descriptively.

## Scope of current report

Only the four **R03, 7,500-second-budget** runs are analyzed here: diloco8 OFF/AWARE and diloco64 OFF/AWARE. Each finished 100 epochs on Nancy graffiti-1/2/3/4 with CIFAR-100, the same native NCCL Ring configuration and 128-step local validation. DDP will be incorporated after the DDP runs are complete and validated.
