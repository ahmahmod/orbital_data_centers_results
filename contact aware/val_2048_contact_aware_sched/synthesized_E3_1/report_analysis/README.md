# E3_1 contact-aware performance analysis

This directory contains a reproducible OFF/AWARE comparison for DiLoCo H8/H64 and Gossip H8/H64, based on the eight results directories in `../diloco/results` and `../gossip/results`.

Run from a checked-out copy of **orbital_data_centers_results**:

```bash
python3 -m pip install matplotlib
bash "contact aware/val_2048_contact_aware_sched/synthesized_E3_1/report_analysis/run_e3_report.sh"
```

This creates `report_analysis/csv/` with full per-run numerical validation checkpoints, thresholds 50/60/70%, communication operation records, message staleness and summaries. It also generates PNG and vector PDF charts for OFF/AWARE accuracy, time to thresholds, DiLoCo ready-to-complete, exposure, deferral, rendezvous, logical traffic, Gossip completed transmissions, applied updates, queue drops and staleness.

`verified_metrics_snapshot.csv` is a compact, source-checked snapshot of the December 2 R01 experiments, **not** a substitute for re-exporting the full raw CSVs. Its accuracy thresholds are from **complete four-rank mean validation** (`validation_aggregate.csv`), not the rank-0-only Gossip thresholds in `e3_summary.json`. All values in this file use seconds, percent and decimal GB.

**Interpretation constraints:**
- DiLoCo OFF/AWARE modifies communication admission, not H or logical payload. Collective AllReduce needs a jointly feasible ring topology and reverse ACK contacts.
- Gossip AWARE checks bidirectional peer/ACK feasibility and uses latest-model bounded queues, so completed sends, received snapshots and applied snapshots are different quantities.
- The outage-exposure count is interval overlap **risk**, not confirmed transport failure.
- Cumulative deferral/rendezvous worker-seconds overlap in wall-clock time; do not sum them as total job latency.
- `logical_GB` is DiLoCo collective input or Gossip model-send payload, **not** measured attributable TCP bytes.
- E1 continuous results are in `/continuous_connectivity` and in the supplied report, but differ in execution environment/backends. Avoid causal outage claims from E1–E3 alone.
- Gossip H8 OFF is marked failed in execution status despite 100 recorded mean validation epochs. Results are provisional and represent only one R01 run.

For publication, replicate runs and include the actual applied contact-plan, per-flow TCP counters, observed transport durations, queue replacement reasons, and paired common-hardware OFF/AWARE comparisons.
