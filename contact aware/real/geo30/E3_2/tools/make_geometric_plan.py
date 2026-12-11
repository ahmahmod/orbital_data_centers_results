#!/usr/bin/env python3
"""Build an E3_2 geometric contact plan (traces/<name>/) from an ODC-Bench plan.

Writes, for four satellites given in ring order:
  traces/<name>/directed_trace_geometric.csv  every geometrically feasible window
  traces/<name>/manifest.json                 ring / all-pairs / per-link stats
  traces/<name>/plan_timeline.svg             24 h timeline

The CSV is the same file `odcbench export --links geometric --tc <sats>` writes
(one row per raw.csv.gz window, gaps filled with available=0 rows), so a plan
built here and one exported by ODC-Bench are byte-identical. Only the Python
standard library is needed; ODC-Bench itself does not have to be installed.

Example (the frequent-outage plans; geo30 is reproduced the same way):
  python3 tools/make_geometric_plan.py --odc ~/Documents/odc-bench --all-fq
  python3 tools/make_geometric_plan.py --odc ~/Documents/odc-bench --name fq53 \
      --sats SAT-000-009,SAT-003-006,SAT-000-010,SAT-016-014
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, statistics

ROOT = Path(__file__).resolve().parent.parent
PLAN = 'w30-550.grid.k4.r3500'
VIEW = PLAN + '@1g.1d'
RATE = 1_000_000_000
DAY = 86400.0
HORIZONS = (3, 6, 9)
# Frequent-outage four-worker rings (ring order) found by scanning every ring of
# the w30-550 / 3,500 km geometry: about 61 ring outages a day (2.5/h) instead
# of geo30's 31. The geometry is the same in C01, C02 and C05.
FQ = {
    'fq23': ('SAT-000-009', 'SAT-003-006', 'SAT-011-023', 'SAT-012-021'),
    'fq27': ('SAT-000-009', 'SAT-003-005', 'SAT-010-025', 'SAT-003-006'),
    'fq40': ('SAT-000-009', 'SAT-003-006', 'SAT-000-011', 'SAT-016-014'),
    'fq53': ('SAT-000-009', 'SAT-003-006', 'SAT-000-010', 'SAT-016-014'),
    'fq56': ('SAT-000-009', 'SAT-017-011', 'SAT-014-016', 'SAT-018-011'),  # hierarchical-capable
    'fq85': ('SAT-000-009', 'SAT-017-011', 'SAT-015-015', 'SAT-018-012'),
}
NOTES = [
    'This trace represents geometrically feasible links, NOT a CPD FCP or +grid terminal-constrained designed allocation.',
    'Ring availability requires simultaneous availability of all eight directed ring connections.',
    'All-pairs availability requires all twelve directed worker-to-worker connections.',
    'Contact windows, including horizon boundaries, recomputed from directed trace intervals.',
]


def contact_rows(plan_dir, sats):
    """Raw windows between the workers: {(src, dst): [(t0, t1, mean_delay_ms)]}."""
    names = {}
    with open(plan_dir / 'nodes.csv', newline='') as f:
        for r in csv.DictReader(f):
            names[int(r['id'])] = r['tb_name']
    keep = {i for i, n in names.items() if n in sats}
    if len(keep) != len(sats):
        raise SystemExit(f'unknown satellites: {set(sats) - {names[i] for i in keep}}')
    out = {}
    with gzip.open(plan_dir / 'plan' / 'raw.csv.gz', 'rt', newline='') as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            a, b = int(row[1]), int(row[2])
            if a in keep and b in keep:
                s, e = max(0.0, float(row[3])), min(DAY, float(row[4]))
                if e > s:
                    out.setdefault((names[a], names[b]), []).append(
                        (s, e, 0.5 * (float(row[6]) + float(row[7])) / 1000.0))
    for v in out.values():
        v.sort()
    return out


def write_trace(path, sats, rows):
    """Mirror of odcbench.export.export_tc_workers(links='geometric')."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['scenario_id', 'src', 'dst', 't_start_s', 't_end_s', 'available', 'rate_bps', 'prop_delay_ms'])
        for a in sats:
            for b in sats:
                if a == b:
                    continue
                t = 0.0
                for s, e, dms in rows.get((a, b), []):
                    s = max(s, t)
                    if e <= s:
                        continue
                    if s > t + 1e-9:
                        w.writerow([VIEW, a, b, f'{t:.3f}', f'{s:.3f}', 0, 0, '0'])
                    w.writerow([VIEW, a, b, f'{s:.3f}', f'{e:.3f}', 1, RATE, f'{dms:.4f}'])
                    t = e
                if t < DAY - 1e-9:
                    w.writerow([VIEW, a, b, f'{t:.3f}', f'{DAY:.3f}', 0, 0, '0'])


def read_up(path):
    up, count = {}, {}
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            k = (r['src'], r['dst'])
            count[k] = count.get(k, 0) + 1
            if int(r['available']) and float(r['rate_bps']) > 0:
                up.setdefault(k, []).append((float(r['t_start_s']), float(r['t_end_s'])))
    return up, count


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1] + 1e-6:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def intersect(a, b):
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        s, e = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if e > s:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def joint(up, edges):
    cur = [(0.0, DAY)]
    for k in edges:
        cur = intersect(cur, merge(up.get(k, [])))
    return merge(cur)


def window_stats(windows, horizon):
    w = [(max(0, s), min(horizon, e)) for s, e in windows if s < horizon and e > 0]
    gaps, t = [], 0.0
    for s, e in w:
        if s > t + 1e-6:
            gaps.append(s - t)
        t = e
    if horizon > t + 1e-6:
        gaps.append(horizon - t)
    c = [e - s for s, e in w]
    tot = sum(c)
    r = lambda x: round(x, 3)
    return dict(availability_pct=r(100 * tot / horizon), outage_pct=r(100 - 100 * tot / horizon),
                contact_windows=len(c), outage_windows=len(gaps),
                contact_median_s=r(statistics.median(c)) if c else None,
                outage_median_s=r(statistics.median(gaps)) if gaps else None,
                contact_max_s=r(max(c)) if c else 0, outage_max_s=r(max(gaps)) if gaps else 0,
                total_connected_s=r(tot))


def git_blob_sha(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def manifest(name, sats, trace):
    up, count = read_up(trace)
    ring = [(sats[i], sats[(i + 1) % 4]) for i in range(4)]
    ring = [e for a, b in ring for e in ((a, b), (b, a))]
    mesh = [(a, b) for a in sats for b in sats if a != b]
    rw, mw = joint(up, ring), joint(up, mesh)
    conn = dict(day=dict(ring=window_stats(rw, DAY), all_pairs=window_stats(mw, DAY)),
                horizons={f'{h}h': dict(ring=window_stats(rw, h * 3600.), all_pairs=window_stats(mw, h * 3600.))
                          for h in HORIZONS + (24,)})
    links = {}
    for a, b in mesh:
        s = window_stats(merge(up.get((a, b), [])), DAY)
        if s['availability_pct'] == 100:
            s = {k: (int(v) if isinstance(v, float) and v == int(v) else v) for k, v in s.items()}
        links[f'{a} -> {b}'] = dict(s, segment_count=count[(a, b)])
    return {
        'schema_version': '1.0', 'plan_id': name,
        'source_type': 'orbital_geometric_potential_not_terminal_scheduled', 'source_tool': 'ODCBench',
        'source_plan': VIEW, 'source_csv': trace.name, 'source_git_blob_sha': git_blob_sha(trace),
        'reference_duration_s': int(DAY),
        'trace_format': ['scenario_id', 'src', 'dst', 't_start_s', 't_end_s', 'available', 'rate_bps', 'prop_delay_ms'],
        'worker_mapping': {str(i): s for i, s in enumerate(sats)}, 'ring_order': list(sats),
        'ring_directed_edges': [list(e) for e in ring], 'pair_count': len(mesh),
        'trace_row_count': sum(count.values()), 'nominal_rate_when_up_bps': RATE,
        'connectivity': conn, 'per_directed_link': links, 'notes': NOTES,
    }, rw, mw, up


def timeline_svg(name, sats, rw, mw, up):
    W, H, x0, x1 = 1450, 700, 220, 1410
    X = lambda t: x0 + (x1 - x0) * t / DAY
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}"><rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="35" y="41" font-family="Arial" font-size="27" font-weight="bold" fill="#1d3348">{name}: 24-hour contact timeline</text>',
         '<text x="35" y="70" font-family="Arial" font-size="15" fill="#536477">Ring (green), full mesh (blue), individual directed pairs (slate); gaps in light gray. 1 Gbps when up.</text>']
    for h in range(0, 25, 2):
        x = X(h * 3600)
        o.append(f'<line x1="{x}" y1="97" x2="{x}" y2="610" stroke="#E4EAF0"/><text x="{x}" y="91" text-anchor="middle" font-family="Arial" font-size="12" fill="#52616E">{h}h</text>')
    rows = [('Ring (8 directed)', rw, '#109C79', True), ('Full mesh (12)', mw, '#2F6FB2', True)]
    rows += [(f'{a[4:]} -> {b[4:]}', merge(up.get((a, b), [])), '#5B6B7A', False) for a in sats for b in sats if a != b]
    y = 120
    for label, w, colour, bold in rows:
        weight = ' font-weight="bold"' if bold else ''
        o.append(f'<text x="208" y="{y + 14}" font-family="Arial" text-anchor="end" font-size="{14 if bold else 12}"{weight} fill="#283B4C">{label}</text>'
                 f'<rect x="{x0}" y="{y}" width="{x1 - x0}" height="18" rx="2" fill="#EDF1F5"/>')
        for s, e in w:
            o.append(f'<rect x="{X(s):.2f}" y="{y}" width="{max(X(e) - X(s), 0.5):.2f}" height="18" fill="{colour}"/>')
        y += 34 if bold else 31
    o.append('</svg>')
    return '\n'.join(o) + '\n'


def build(odc, name, sats, out_root):
    plan_dir = Path(odc).expanduser() / 'data' / PLAN
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)
    trace = out / 'directed_trace_geometric.csv'
    write_trace(trace, sats, contact_rows(plan_dir, set(sats)))
    m, rw, mw, up = manifest(name, sats, trace)
    (out / 'manifest.json').write_text(json.dumps(m, indent=2) + '\n')
    (out / 'plan_timeline.svg').write_text(timeline_svg(name, sats, rw, mw, up))
    r = m['connectivity']['day']['ring']
    print(f"{name}: ring up {r['availability_pct']}%, {r['outage_windows']} outages/day, "
          f"longest {r['outage_max_s']} s -> {out}")


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--odc', required=True, help='ODC-Bench checkout holding data/' + PLAN)
    p.add_argument('--name', help='plan name, e.g. fq53')
    p.add_argument('--sats', help='four satellites in ring order, comma separated')
    p.add_argument('--all-fq', action='store_true', help='build every plan in FQ')
    p.add_argument('--out', default=str(ROOT / 'traces'))
    a = p.parse_args()
    plans = dict(FQ) if a.all_fq else {}
    if a.name:
        plans[a.name] = tuple(a.sats.split(',')) if a.sats else FQ[a.name]
    if not plans or any(len(v) != 4 for v in plans.values()):
        p.error('give --all-fq, or --name with four --sats (or a name from FQ)')
    for n, s in plans.items():
        build(a.odc, n, s, Path(a.out))
