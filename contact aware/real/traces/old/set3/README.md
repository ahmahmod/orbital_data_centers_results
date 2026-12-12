# set3 — Alternative B — increased all-pairs availability

**Source:** `near30_more_mesh_available`. These contacts are orbital-geometry-derived feasible ISLs from ODCBench raw data, **not** a full constellation-wide CPD terminal allocation. Assumed direct-link rate is 1 Gbps.

## Worker ranks / ring order

- Rank 0: `SAT-006-025`
- Rank 1: `SAT-008-021`
- Rank 2: `SAT-013-015`
- Rank 3: `SAT-009-022`

The logical ring follows ranks 0→1→2→3→0 (both directions). E3_2's **existing contact-aware collective policy requires all 12 directed worker pairs**, not just the ring's 8 directed edges. No change to training semantics is implied by choosing this set.

## Contact statistics

| Duration | Ring % | Ring windows | Longest ring outage (s) | All-pairs % | All-pairs windows | Longest all-pairs outage (s) |
|---|---:|---:|---:|---:|---:|---:|
| 3 h | 39.111 | 8 | 1604.316 | 30.435 | 4 | 2047.759 |
| 6 h | 39.111 | 16 | 1604.316 | 30.435 | 8 | 2047.760 |
| 9 h | 38.081 | 23 | 1604.316 | 30.128 | 12 | 2047.760 |

![Six-hour plan timeline](plan_timeline.svg)

`3h/`, `6h/`, `9h/` each contain the full 8-column directed trace, common ring and all-pairs window tables, and a manifest. Contacts recur approximately with orbital motion; the timing is not manually repeated every hour. Derived traces are for experiment comparison, not evidence that every feasible link can be simultaneously allocated by the optical terminal scheduler.
