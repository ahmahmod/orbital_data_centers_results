"""Choose an E3_2 trace and align its first simultaneous ring contact to t=0.

Generated replay CSVs are deterministic and never modify original sources.
"""
from pathlib import Path
from collections import defaultdict
import argparse, csv, hashlib, json, os

ROOT=Path(__file__).resolve().parent
OLD={
 'set1':('SAT-000-009','SAT-000-010','SAT-007-029','SAT-007-028'),
 'set2':('SAT-000-012','SAT-014-020','SAT-011-024','SAT-014-021'),
 'set3':('SAT-006-025','SAT-008-021','SAT-013-015','SAT-009-022'),
}
GEO={
 'geo13':('SAT-000-009','SAT-000-010','SAT-007-002','SAT-007-001'),
 'geo30':('SAT-000-009','SAT-000-010','SAT-013-020','SAT-013-019'),
 'geo45':('SAT-000-009','SAT-000-010','SAT-017-015','SAT-017-014'),
 'geo61':('SAT-000-009','SAT-000-010','SAT-001-011','SAT-001-010'),
}
# Frequent-outage rings (about 61 ring outages a day instead of 31), same
# w30-550 geometry as geo*; built by tools/make_geometric_plan.py --all-fq.
FQ={
 'fq23':('SAT-000-009','SAT-003-006','SAT-011-023','SAT-012-021'),
 'fq27':('SAT-000-009','SAT-003-005','SAT-010-025','SAT-003-006'),
 'fq40':('SAT-000-009','SAT-003-006','SAT-000-011','SAT-016-014'),
 'fq53':('SAT-000-009','SAT-003-006','SAT-000-010','SAT-016-014'),
 'fq56':('SAT-000-009','SAT-017-011','SAT-014-016','SAT-018-011'),  # hierarchical-capable
 'fq85':('SAT-000-009','SAT-017-011','SAT-015-015','SAT-018-012'),
}
GEO.update(FQ)  # geometric plans: same source layout and first-contact alignment
SETS={**OLD,**GEO}
HOURS=(3,6,9)
COLUMNS=('scenario_id','src','dst','t_start_s','t_end_s','available','rate_bps','prop_delay_ms')


def selected_set(value=None):
    value=value if value is not None else os.getenv('TRACE_SET','geo30')
    if value not in SETS:raise ValueError(f'TRACE_SET must be one of {tuple(SETS)}; got {value!r}')
    return value


def selected_hours(value=None):
    value=value if value is not None else os.getenv('TRACE_HOURS','6')
    try:h=int(value)
    except (TypeError,ValueError):raise ValueError('TRACE_HOURS must be 3, 6, or 9') from None
    if h not in HOURS:raise ValueError('TRACE_HOURS must be 3, 6, or 9')
    return h


def satellites(value=None):
    return SETS[selected_set(value)]


def source_path(name,h):
    if name in GEO:return ROOT/'traces'/name/'directed_trace_geometric.csv'
    return ROOT/'traces'/'old'/name/f'{h}h'/'directed_trace.csv'


def _read_source(path,names):
    pairs=defaultdict(list)
    with path.open(newline='') as fp:
        reader=csv.DictReader(fp)
        if not reader.fieldnames or any(k not in reader.fieldnames for k in COLUMNS):
            raise ValueError(f'Unsupported trace schema in {path}')
        for r in reader:
            s,e=float(r['t_start_s']),float(r['t_end_s'])
            if not (0<=s<e):raise ValueError(f'Invalid contact interval: {r}')
            pairs[r['src'],r['dst']].append((s,e,r))
    expected={(a,b) for a in names for b in names if a!=b}
    if set(pairs)!=expected:raise ValueError(f'Trace has wrong worker pairs: {path}')
    ends=set()
    for pair,segments in pairs.items():
        segments.sort(key=lambda t:t[0])
        if abs(segments[0][0])>0.001:raise ValueError(f'Initial trace gap: {pair}')
        for old,new in zip(segments,segments[1:]):
            if abs(old[1]-new[0])>0.002:raise ValueError(f'Trace gap/overlap: {pair}')
        ends.add(round(segments[-1][1],3))
    if len(ends)!=1:raise ValueError('Different source durations by link')
    return pairs,ends.pop()


def _ring_windows(pairs,names,period):
    required=[]
    for i,a in enumerate(names):
        b=names[(i+1)%4]
        required.extend(((a,b),(b,a)))
    bounds=sorted({0.,period}|{v for edge in required for s,e,r in pairs[edge] for v in (s,e)})
    windows=[]
    for s,e in zip(bounds,bounds[1:]):
        if e<=s:continue
        middle=(s+e)/2
        if all(any(a<=middle<b and int(r['available']) and float(r['rate_bps'])>0
                   for a,b,r in pairs[p]) for p in required):
            if windows and abs(windows[-1][1]-s)<0.00001:windows[-1]=(windows[-1][0],e)
            else:windows.append((s,e))
    return windows


def build_aligned(name,hours):
    name=selected_set(name);h=selected_hours(hours)
    src=source_path(name,h)
    if not src.is_file():raise FileNotFoundError(f'Missing source contact plan: {src}')
    names=satellites(name)
    pairs,period=_read_source(src,names)
    windows=_ring_windows(pairs,names,period)
    if not windows:raise ValueError(f'{name} has no simultaneous bidirectional ring contact')
    offset=windows[0][0]
    duration=h*3600
    target=ROOT/'traces'/'_aligned'/name/f'{h}h'/'directed_trace.csv'
    meta=target.with_name('alignment.json')
    config=dict(trace_set=name,trace_hours=h,source_csv=str(src.relative_to(ROOT)),
                source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                source_duration_s=period,first_ring_contact_start_s=offset,
                duration_s=duration,periodically_wrapped=(offset+duration>period+0.001),
                alignment_policy='first_bidirectional_ring_contact',
                workers_rank_order=list(names))
    if target.is_file() and meta.is_file():
        try:
            if json.loads(meta.read_text())==config:return target
        except (ValueError,OSError):pass
    target.parent.mkdir(parents=True,exist_ok=True)
    records=[]
    for pair,segments in sorted(pairs.items()):
        for s,e,r in segments:
            for cycle in range(int((offset+duration)/period)+2):
                start=max(0.,s+cycle*period-offset)
                end=min(float(duration),e+cycle*period-offset)
                if end-start>1e-7:
                    records.append({**r,'t_start_s':f'{start:.6f}',
                                    't_end_s':f'{end:.6f}'})
    records.sort(key=lambda r:(r['src'],r['dst'],float(r['t_start_s'])))
    grouped=defaultdict(list)
    for r in records:grouped[r['src'],r['dst']].append(r)
    if set(grouped)!=set(pairs):raise ValueError('Missing aligned directed pair')
    for pair,rows in grouped.items():
        if abs(float(rows[0]['t_start_s']))>1e-5 or abs(float(rows[-1]['t_end_s'])-duration)>1e-5:
            raise ValueError(f'Incomplete aligned duration: {pair}')
        if any(abs(float(p['t_end_s'])-float(q['t_start_s']))>1e-5 for p,q in zip(rows,rows[1:])):
            raise ValueError(f'Gap in aligned contact trace: {pair}')
    for i,a in enumerate(names):
        b=names[(i+1)%4]
        for pair in ((a,b),(b,a)):
            r=grouped[pair][0]
            if not (int(r['available']) and float(r['rate_bps'])>0):
                raise ValueError(f'First ring contact not aligned: {pair}')
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile('w',newline='',dir=target.parent,prefix='.aligned_',delete=False) as fp:
        temporary=Path(fp.name)
        writer=csv.DictWriter(fp,fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows({k:r[k] for k in COLUMNS} for r in records)
    os.replace(temporary,target)
    meta.write_text(json.dumps(config,indent=2)+'\n')
    return target


def trace_path(set_name=None,hours=None):
    return build_aligned(selected_set(set_name),selected_hours(hours))


def validate_satellites(trace,names):
    expected={(a,b) for a in names for b in names if a!=b}
    with Path(trace).open(newline='') as fp:
        present={(r['src'],r['dst']) for r in csv.DictReader(fp)}
    if present!=expected:
        raise ValueError(f'Trace does not match TRACE_SET: missing={expected-present}, extra={present-expected}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--set',choices=tuple(SETS))
    p.add_argument('--hours',type=int,choices=HOURS)
    a=p.parse_args()
    path=trace_path(a.set,a.hours)
    info=json.loads(path.with_name('alignment.json').read_text())
    print(path)
    print(f"TRACE_SET={info['trace_set']}, first ring contact source t={info['first_ring_contact_start_s']:.3f}s, "
          f"aligned duration={info['duration_s']}s, cyclic wrap={info['periodically_wrapped']}",
          file=__import__('sys').stderr)
