# set2 — Alternative A — more frequent ring contacts

**Source:** `near30_more_ring_contacts`. These contacts are orbital-geometry-derived feasible ISLs from ODCBench raw data, **not** a full constellation-wide CPD terminal allocation. Assumed direct-link rate is 1 Gbps.

## Worker ranks / ring order

- Rank 0: `SAT-000-012`
- Rank 1: `SAT-014-020`
- Rank 2: `SAT-011-024`
- Rank 3: `SAT-014-021`

The logical ring follows ranks 0→1→2→3→0 (both directions). E3_2's **existing contact-aware collective policy requires all 12 directed worker pairs**, not just the ring's 8 directed edges. No change to training semantics is implied by choosing this set.

## Contact statistics

| Duration | Ring % | Ring windows | Longest ring outage (s) | All-pairs % | All-pairs windows | Longest all-pairs outage (s) |
|---|---:|---:|---:|---:|---:|---:|
| 3 h | 30.356 | 8 | 1840.696 | 23.817 | 4 | 2226.425 |
| 6 h | 29.972 | 16 | 1840.697 | 23.817 | 8 | 2226.426 |
| 9 h | 28.653 | 23 | 1840.697 | 22.660 | 12 | 2226.426 |

![Six-hour plan timeline](plan_timeline.svg)

`3h/`, `6h/`, `9h/` each contain the full 8-column directed trace, common ring and all-pairs window tables, and a manifest. Contacts recur approximately with orbital motion; the timing is not manually repeated every hour. Derived traces are for experiment comparison, not evidence that every feasible link can be simultaneously allocated by the optical terminal scheduler.
