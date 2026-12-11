# set1 — Current orbital geometry reference

**Source:** `ODCBench-C01-raw-geometry`. These contacts are orbital-geometry-derived feasible ISLs from ODCBench raw data, **not** a full constellation-wide CPD terminal allocation. Assumed direct-link rate is 1 Gbps.

## Worker ranks / ring order

- Rank 0: `SAT-000-009`
- Rank 1: `SAT-000-010`
- Rank 2: `SAT-007-029`
- Rank 3: `SAT-007-028`

The logical ring follows ranks 0→1→2→3→0 (both directions). E3_2's **existing contact-aware collective policy requires all 12 directed worker pairs**, not just the ring's 8 directed edges. No change to training semantics is implied by choosing this set.

## Contact statistics

| Duration | Ring % | Ring windows | Longest ring outage (s) | All-pairs % | All-pairs windows | Longest all-pairs outage (s) |
|---|---:|---:|---:|---:|---:|---:|
| 3 h | 31.986 | 4 | 2005.874 | 30.568 | 4 | 2044.154 |
| 6 h | 31.986 | 8 | 2005.876 | 30.568 | 8 | 2044.155 |
| 9 h | 31.269 | 12 | 2005.876 | 29.910 | 12 | 2044.155 |

![Six-hour plan timeline](plan_timeline.svg)

`3h/`, `6h/`, `9h/` each contain the full 8-column directed trace, common ring and all-pairs window tables, and a manifest. Contacts recur approximately with orbital motion; the timing is not manually repeated every hour. Derived traces are for experiment comparison, not evidence that every feasible link can be simultaneously allocated by the optical terminal scheduler.
