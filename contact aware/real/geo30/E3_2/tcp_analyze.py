"""Conservative interval-based TCP analysis, no exact event timestamps."""
import argparse,bisect,csv,json,collections,sys
from pathlib import Path
from tcp_monitor import COUNTERS,endpoint
def read(p):
    if not p.is_file():return []
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(p,rows,fields):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def integer(x):
    try:return int(x)
    except (ValueError,TypeError):return None
def real(x):
    try:return float(x)
    except (ValueError,TypeError):return None
# Kernel counters that expose outage behavior: retransmission timeouts,
# connections aborted after tcp_retries2, resets and tail-loss probes.
NSTAT_KEYS=('TcpRetransSegs','TcpExtTCPTimeouts','TcpExtTCPAbortOnTimeout','TcpExtTCPLossProbes',
            'TcpExtTCPSpuriousRTOs','TcpExtTCPAbortOnData','TcpExtTCPAbortOnClose','TcpEstabResets',
            'TcpAttemptFails','TcpExtTCPSynRetrans')
def stream(p):
    """Rows one at a time: raw TCP samples are ~1 M rows (~200 MB) per rank."""
    if not p.is_file():return
    with p.open(newline='') as f:yield from csv.DictReader(f)
def nstat_deltas(src,rank,start,end):
    first,last={},{}
    for r in stream(src/f'nstat_rank{rank}.csv'):
        k=r.get('counter')
        if k not in NSTAT_KEYS:continue
        t=real(r.get('unix_s'));v=integer(r.get('value'))
        if t is None or v is None:continue
        if t<start-5 or t>end+5:continue
        first.setdefault(k,v);last[k]=v
    return {k:(last[k]-first[k]) for k in NSTAT_KEYS if k in first and k in last}
STATES=('rto','backoff','cwnd','ssthresh','unacked','notsent','rtt','timer')
_intern=sys.intern
def compact(row):
    """(unix_s, sample, counters..., state strings) -- a fraction of a dict's memory."""
    return (float(row['unix_s']),int(row['sample']),
            tuple(integer(row.get(k)) for k in COUNTERS),
            tuple(_intern(row.get(k) or '') for k in STATES))
def analyze(root):
    root=Path(root);cfg=json.loads((root/'e2_run_config.json').read_text())
    start=float(cfg['init_unix_s']);end=start+float(cfg['duration_s'])
    src=root/'tcp_monitor';out=root/'tcp_analysis';out.mkdir(exist_ok=True)
    statuses=[];coverage=[]
    cut={}
    for rank in range(4):
        v=read(root/f'validation_rank{rank}.csv')
        cut[rank]=min(end,max([float(x['unix_time_s']) for x in v]+[start]))
    ops=collections.defaultdict(list)
    for op in read(root/'e3_communication_operations.csv'):
        if op.get('start_unix') and op.get('complete_unix'):ops[int(op['rank'])].append(op)
    edges=collections.defaultdict(list)
    if cfg.get('tc_applied'):
        for rank in range(4):
            for x in read(root/f'replay_rank{rank}.csv'):
                edges[x['src'],x['dst']].append((float(x['applied_unix_s']),int(x['available'])))
    ip_to_sat={x['ip']:x['sat'] for x in cfg['nodes']}
    sample_s=cfg.get('tcp_monitor',{}).get('sample_ms',100)/1000
    ci={k:i for i,k in enumerate(COUNTERS)};si={k:i for i,k in enumerate(STATES)}
    fields=['rank','socket_id','local','peer','begin_unix','end_unix','elapsed_s',*COUNTERS,*STATES]
    sums={k:None for k in COUNTERS}
    gaps=resets=interval_count=socket_count=0
    rounds=[];recovery=[];backoff=[]
    iv_file=(out/'tcp_intervals.csv').open('w',newline='')
    iv=csv.writer(iv_file);iv.writerow(fields)
    # One rank at a time keeps peak memory to a single rank's samples.
    for rank in range(4):
        status={}
        try:status=json.loads((src/f'monitor_status_rank{rank}.json').read_text());statuses.append(status)
        except (OSError,ValueError):pass
        by=collections.defaultdict(list);samples=set();n=0;first=last=None
        for row in stream(src/f'socket_stats_rank{rank}.csv'):
            if not row.get('local') or not row.get('peer') or integer(row.get('sample')) is None:continue
            try:c=compact(row)
            except (ValueError,TypeError,KeyError):continue
            n+=1;samples.add(c[1])
            first=c[0] if first is None else min(first,c[0]);last=c[0] if last is None else max(last,c[0])
            by[(row['cookie'] or row['inode'],_intern(row['local']),_intern(row['peer']))].append(c)
        coverage.append(dict(rank=rank,rows=n,sample_count=len(samples),complete=bool(status.get('complete')),
            first_unix=first,last_unix=last,attempts=status.get('attempts'),errors=status.get('error_count',0)))
        del samples
        socket_count+=len(by)
        begins=[];ends=[];deltas=[]
        for (ident,local,peer),seq in by.items():
            seq.sort(key=lambda x:x[0])
            for a,b in zip(seq,seq[1:]):
                t,u=a[0],b[0]
                if t<start or u>cut[rank]:continue
                if b[1]!=a[1]+1:gaps+=1;continue
                d=[]
                for x,y in zip(a[2],b[2]):
                    d.append(y-x if x is not None and y is not None and y>=x else None)
                    if x is not None and y is not None and y<x:resets+=1
                iv.writerow([rank,ident,local,peer,t,u,u-start,*['' if x is None else x for x in d],*b[3]])
                interval_count+=1
                begins.append(t);ends.append(u);deltas.append(tuple(d))
                for k,x in zip(COUNTERS,d):
                    if x is not None:sums[k]=(sums[k] or 0)+x
        order=sorted(range(len(begins)),key=begins.__getitem__)
        begins=[begins[i] for i in order];ends=[ends[i] for i in order];deltas=[deltas[i] for i in order]
        del order
        for op in ops.get(rank,[]):
            a,b=float(op['start_unix']),float(op['complete_unix'])
            idx=[i for i in range(bisect.bisect_left(begins,a),bisect.bisect_right(begins,b)) if ends[i]<=b]
            tot={}
            for k,j in ci.items():
                vals=[deltas[i][j] for i in idx if deltas[i][j] is not None]
                tot[k]=sum(vals) if vals else None
            rounds.append(dict(rank=rank,step=op['step'],comm_id=op['comm_id'],start_unix=a,complete_unix=b,duration_s=b-a,
                exposed=op.get('transport_outage_exposed',''),samples=len(idx),**tot))
        del begins,ends,deltas
        acked,unacked,boff,rto=ci['bytes_acked'],si['unacked'],si['backoff'],si['rto']
        for (ident,local,peer),seq in by.items():
            st=[x[0] for x in seq]
            a_sat=ip_to_sat.get(endpoint(local)[0]);b_sat=ip_to_sat.get(endpoint(peer)[0])
            if a_sat and b_sat:
                changes=sorted([(t,0,v) for t,v in edges[a_sat,b_sat]]+[(t,1,v) for t,v in edges[b_sat,a_sat]])
                state=[None,None];down=None
                for t,i,v in changes:
                    old=all(x==1 for x in state);state[i]=v
                    if None in state:continue
                    now=all(x==1 for x in state)
                    if not now and down is None:down=t
                    if not now or down is None:continue
                    if not old and start<=t<=cut[rank]:
                        j=bisect.bisect_right(st,t)-1
                        if j>=0 and st[j]>=down and st[j]>=t-3*sample_s:
                            prev=seq[j];baseline=prev[2][acked]
                            if (integer(prev[3][unacked]) or 0)>0 and baseline is not None:
                                k=next((k for k in range(j+1,len(seq)) if st[k]<=cut[rank] and (seq[k][2][acked] or 0)>baseline),None)
                                recovery.append(dict(rank=rank,socket_id=ident,local=local,peer=peer,outage_start_unix=down,reopen_unix=t,
                                    ack_sample_unix=st[k] if k is not None else None,recovery_upper_s=max(0,st[k]-t) if k is not None else None,
                                    recovery_lower_s=max(0,st[k-1]-t) if k is not None else None,censored=int(k is None)))
                    down=None
            # Exponential RTO backoff: a socket stuck in backoff when the contact
            # reopens waits up to TCP_RTO_MAX (120 s) before its next retry.
            pts=[(x[0],integer(x[3][boff]) or 0,real(x[3][rto]),integer(x[3][unacked]) or 0)
                 for x in seq if start<=x[0]<=cut[rank]]
            if pts:
                stalled=sum(q[0]-p_[0] for p_,q in zip(pts,pts[1:]) if p_[1]>0 and p_[3]>0)
                backoff.append(dict(rank=rank,socket_id=ident,local=local,peer=peer,samples=len(pts),
                    max_backoff=max(p_[1] for p_ in pts),max_rto_ms=max((p_[2] for p_ in pts if p_[2] is not None),default=None),
                    samples_in_backoff=sum(p_[1]>0 for p_ in pts),stalled_with_unacked_s=stalled))
        del by
    iv_file.close()
    totals=sums
    write(out/'tcp_round_metrics.csv',rounds,['rank','step','comm_id','start_unix','complete_unix','duration_s','exposed','samples',*COUNTERS])
    write(out/'tcp_recovery_metrics.csv',recovery,['rank','socket_id','local','peer','outage_start_unix','reopen_unix','ack_sample_unix','recovery_upper_s','recovery_lower_s','censored'])
    write(out/'tcp_socket_backoff.csv',backoff,['rank','socket_id','local','peer','samples','max_backoff','max_rto_ms','samples_in_backoff','stalled_with_unacked_s'])
    nstat={rank:nstat_deltas(src,rank,start,min(end,cut[rank])) for rank in range(4)}
    nstat_total={k:sum(v.get(k,0) for v in nstat.values()) for k in NSTAT_KEYS if any(k in v for v in nstat.values())}
    summary=dict(scope='trainer-owned peer TCP candidates, excludes rendezvous port; not verified training-data-only (NCCL/Gloo bootstrap and control may remain)',
        rank_statuses=statuses,rank_coverage=coverage,observed_ranks=[c['rank'] for c in coverage if c['rows']],
        missing_ranks=[c['rank'] for c in coverage if not c['rows']],monitor_complete=len(statuses)==4 and all(s.get('complete') for s in statuses),
        socket_count=socket_count,interval_count=interval_count,missing_sample_intervals=gaps,counter_resets=resets,
        totals=totals,retx_ratio_pct=100*totals['bytes_retrans']/totals['bytes_sent'] if totals['bytes_sent'] and totals['bytes_retrans'] is not None else None,
        recovery_count=len(recovery),round_count=len(rounds),
        recovery_upper_s_max=max((r['recovery_upper_s'] for r in recovery if r['recovery_upper_s'] is not None),default=None),
        recovery_censored=sum(r['censored'] for r in recovery),
        max_backoff=max((b['max_backoff'] for b in backoff),default=None),
        max_rto_ms=max((b['max_rto_ms'] for b in backoff if b['max_rto_ms'] is not None),default=None),
        stalled_with_unacked_s_max=max((b['stalled_with_unacked_s'] for b in backoff),default=None),
        nstat_deltas_by_rank=nstat,nstat_deltas_total=nstat_total,
        kernel_tcp=cfg.get('tcp_kernel_before'),tcp_retries2_policy=cfg.get('tcp_retries2_policy'),
        aborted_on_timeout=nstat_total.get('TcpExtTCPAbortOnTimeout'),
        note='Observed interval deltas only; boundary intervals, socket closure and failed samples can omit bytes. Round totals are conservative; no per-event timing. nstat is namespace-wide.')
    (out/'tcp_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='rank_statuses'},indent=2));return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);a=ap.parse_args();analyze(a.run)

