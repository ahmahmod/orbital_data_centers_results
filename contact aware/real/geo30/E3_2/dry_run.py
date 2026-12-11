#!/usr/bin/env python3
"""Offline E3_2 data/model preflight: NO OAR, SSH, GPU access, or tc changes."""
import argparse,csv,os,tempfile
from collections import defaultdict
from plan_config import SETS, trace_path, validate_satellites
from e3_schedule import ContactScheduler
from tc_agent import load_trace

def windows(links,names,duration,all_pairs=False):
    required={(a,b) for a in names for b in names if a!=b} if all_pairs else {
        e for i in range(4)
        for e in ((names[i],names[(i+1)%4]),(names[(i+1)%4],names[i]))
    }
    bounds=sorted({0.0,float(duration)}|{v for edge in required for s,e,up in links[edge] for v in (s,e)})
    total=0.; count=0; last_end=None
    for a,b in zip(bounds,bounds[1:]):
        if b<=a:continue
        middle=(a+b)/2
        if all(any(s<=middle<e and up for s,e,up in links[edge]) for edge in required):
            total+=b-a
            if last_end is None or abs(a-last_end)>.00001:count+=1
            last_end=b
        else:last_end=None
    return total/duration*100,count

def check(name,hours):
    names=SETS[name];duration=hours*3600
    trace=trace_path(name,hours)
    validate_satellites(trace,names)
    edges=defaultdict(list)
    with trace.open(newline='') as fp:
        for r in csv.DictReader(fp):
            s,e=float(r['t_start_s']),float(r['t_end_s'])
            assert 0<=s<e<=duration and r['available'] in ('0','1'),r
            edges[(r['src'],r['dst'])].append((s,e,int(r['available'])))
    for k,segs in edges.items():
        segs.sort()
        assert abs(segs[0][0])<1e-5 and abs(segs[-1][1]-duration)<1e-5,k
        assert all(abs(a[1]-b[0])<1e-5 for a,b in zip(segs,segs[1:])),k
    for rank,src in enumerate(names):
        peers=[{'sat':dst} for dst in names if src!=dst]
        assert len(load_trace(trace,src,peers,duration))==3
    ring,nring=windows(edges,names,duration)
    all_pct,nall=windows(edges,names,duration,True)
    # The aligned trace must start inside a bidirectional full-ring contact.
    assert all(any(s<=0<e and up for s,e,up in edges[(names[i],names[(i+1)%4])]) and
               any(s<=0<e and up for s,e,up in edges[(names[(i+1)%4],names[i])])
               for i in range(4)), (name,hours,'first ring contact is not up')
    prior=os.environ.get('E3_WORKER_SATS')
    os.environ['E3_WORKER_SATS']=','.join(names)
    try:
        for mode in ('off','aware'):
            with tempfile.TemporaryDirectory(prefix='e3_2_preflight_') as output:
                scheduler=ContactScheduler(trace,1000000000.,duration,0,'diloco64',output,mode=mode)
                try:
                    ws=scheduler.windows(scheduler.required('collective'))
                    calc=sum(w[1]-w[0] for w in ws)/duration*100
                    assert abs(calc-all_pct)<0.02,(name,hours,calc,all_pct)
                finally:scheduler.logfile.close()
    finally:
        if prior is None:os.environ.pop('E3_WORKER_SATS',None)
        else:os.environ['E3_WORKER_SATS']=prior
    print(f'PASS {name} {hours}h: ring={ring:.3f}% ({nring} windows), all_pairs={all_pct:.3f}% ({nall} windows), 12 complete directed links, OFF/AWARE parser')
    import adaptive_config as ac
    outage=ac.max_ring_outage(trace,names,duration)
    timeout=ac.recommended_comm_timeout(trace,names,duration,1800)
    try:groups=ac.format_groups(ac.resolve_groups('auto',trace,names,duration))
    except ValueError:groups='none (E3_HIERARCHICAL unavailable)'
    print(f'     longest ring outage={outage:.0f}s; comm timeout>={timeout}s; '
          f'tcp_retries2 auto={ac.tcp_retries2_for(timeout)}; always-connected planes={groups}')
    
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--set',choices=tuple(SETS),default=os.environ.get('TRACE_SET','set1'))
    p.add_argument('--hours',type=int,choices=(3,6,9),default=int(os.environ.get('TRACE_HOURS','6')))
    p.add_argument('--all',action='store_true')
    a=p.parse_args()
    for name in (tuple(SETS) if a.all else (a.set,)):
        for h in ((3,6,9) if a.all else (a.hours,)):check(name,h)
    print('PASS: offline only; NO OAR, GPU or shaping invoked')
if __name__=='__main__':main()
