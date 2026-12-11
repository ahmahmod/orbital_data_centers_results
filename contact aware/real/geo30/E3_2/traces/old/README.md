# E3_2 orbital-derived contact plans

All CSVs, window tables, manifests and figures are committed to this Git branch.

| Set | Definition | Six-hour ring connectivity | Six-hour ring windows | Six-hour all-pairs connectivity | Six-hour all-pairs windows |
| --- | --- | ---: | ---: | ---: | ---: |
| [set1](set1/README.md) | Original four-worker selection | 31.986% | 8 | 30.568% | 8 |
| [set2](set2/README.md) | Alternative A, more frequent ring slots | 29.972% | 16 | 23.817% | 8 |
| [set3](set3/README.md) | Alternative B, high all-pairs availability | 39.111% | 16 | 30.435% | 8 |

**Comparison figure:** [compare_plans.svg](compare_plans.svg)  
**Machine-readable table (3/6/9 h):** [comparison.csv](comparison.csv)

All three sets contain `3h/directed_trace.csv`, `6h/directed_trace.csv` and `9h/directed_trace.csv`, with corresponding ring/all-pairs windows and manifests. Each set has a six-hour `plan_timeline.svg`.

**Important:** These are ODCBench raw *geometrically feasible* contact opportunities, not a fully CPD-allocated constellation-wide optical schedule. All-pairs availability is the value currently used by the inherited E3_2 conservative collective scheduler; ring availability describes just the eight directed edges of the logical four-worker ring.

Run selection: `TRACE_SET=set2 TRACE_HOURS=6 ... bash diloco/auto.sh`. Start with `bash dry_run.sh --all` for preflight; `bash diloco/auto.sh --dry-run` plans the campaign without an OAR reservation.
