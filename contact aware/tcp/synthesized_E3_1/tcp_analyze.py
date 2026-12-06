"""Conservative interval-based TCP analysis, no exact event timestamps."""
import argparse,bisect,csv,json,collections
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
def analyze(root):
    root=Path(root);cfg=json.loads((root/'e2_run_config.json').read_text())
    start=float(cfg['init_unix_s']);end=start+float(cfg['duration_s'])
    src=root/'tcp_monitor';out=root/'tcp_analysis';out.mkdir(exist_ok=True)
    by=collections.defaultdict(list);statuses=[]
    for rank in range(4):
        p=src/f'monitor_status_rank{rank}.json'
        if p.exists():statuses.append(json.loads(p.read_text()))
        for row in read(src/f'socket_stats_rank{rank}.csv'):
            key=(rank,row['cookie'] or row['inode'],row['local'],row['peer'])
            by[key].append(row)
    cut={}
    for rank in range(4):
        v=read(root/f'validation_rank{rank}.csv')
        cut[rank]=min(end,max([float(x['unix_time_s']) for x in v]+[start]))
    intervals=[];gaps=0;resets=0
    states=('rto','backoff','cwnd','ssthresh','unacked','notsent','rtt','timer')
    for key,seq in by.items():
        seq.sort(key=lambda x:float(x['unix_s']))
        for a,b in zip(seq,seq[1:]):
            t,u=float(a['unix_s']),float(b['unix_s'])
            if t<start or u>cut[key[0]]:continue
            if int(b['sample'])!=int(a['sample'])+1:gaps+=1;continue
            d=dict(rank=key[0],socket_id=key[1],local=key[2],peer=key[3],begin_unix=t,end_unix=u,elapsed_s=u-start)
            for k in COUNTERS:
                x,y=integer(a.get(k)),integer(b.get(k))
                d[k]=y-x if x is not None and y is not None and y>=x else None
                if x is not None and y is not None and y<x:resets+=1
            d.update({k:b.get(k,'') for k in states});intervals.append(d)
    fields=['rank','socket_id','local','peer','begin_unix','end_unix','elapsed_s',*COUNTERS,*states]
    write(out/'tcp_intervals.csv',intervals,fields)
    def total(rows,k):
        v=[x[k] for x in rows if x.get(k) is not None];return sum(v) if v else None
    totals={k:total(intervals,k) for k in COUNTERS}
    rounds=[];byrank=collections.defaultdict(list)
    for x in intervals:byrank[x['rank']].append(x)
    for seq in byrank.values():seq.sort(key=lambda x:x['begin_unix'])
    times={r:[x['begin_unix'] for x in v] for r,v in byrank.items()}
    for op in read(root/'e3_communication_operations.csv'):
        if not op.get('start_unix') or not op.get('complete_unix'):continue
        r=int(op['rank']);a,b=float(op['start_unix']),float(op['complete_unix'])
        seq=byrank[r];tt=times.get(r,[])
        selected=[x for x in seq[bisect.bisect_left(tt,a):bisect.bisect_right(tt,b)] if x['end_unix']<=b]
        rounds.append(dict(rank=r,step=op['step'],comm_id=op['comm_id'],start_unix=a,complete_unix=b,duration_s=b-a,
            exposed=op.get('transport_outage_exposed',''),samples=len(selected),**{k:total(selected,k) for k in COUNTERS}))
    write(out/'tcp_round_metrics.csv',rounds,['rank','step','comm_id','start_unix','complete_unix','duration_s','exposed','samples',*COUNTERS])
    edges=collections.defaultdict(list)
    if cfg.get('tc_applied'):
        for rank in range(4):
            for x in read(root/f'replay_rank{rank}.csv'):
                edges[x['src'],x['dst']].append((float(x['applied_unix_s']),int(x['available'])))
    ip_to_sat={x['ip']:x['sat'] for x in cfg['nodes']}
    recovery=[]
    for key,seq in by.items():
        rank,ident,local,peer=key
        a=ip_to_sat.get(endpoint(local)[0]);b=ip_to_sat.get(endpoint(peer)[0])
        if not a or not b:continue
        changes=sorted([(t,0,v) for t,v in edges[a,b]]+[(t,1,v) for t,v in edges[b,a]])
        state=[None,None];down=None;st=[float(x['unix_s']) for x in seq]
        for t,i,v in changes:
            old=all(x==1 for x in state);state[i]=v
            if None in state:continue
            now=all(x==1 for x in state)
            if not now and down is None:down=t
            if not now or down is None:continue
            if not old and start<=t<=cut[rank]:
                j=bisect.bisect_right(st,t)-1
                if j>=0 and st[j]>=down and st[j]>=t-3*cfg.get('tcp_monitor',{}).get('sample_ms',100)/1000:
                    prev=seq[j];baseline=integer(prev.get('bytes_acked'))
                    if (integer(prev.get('unacked')) or 0)>0 and baseline is not None:
                        k=next((k for k in range(j+1,len(seq)) if st[k]<=cut[rank] and (integer(seq[k].get('bytes_acked')) or 0)>baseline),None)
                        recovery.append(dict(rank=rank,socket_id=ident,local=local,peer=peer,outage_start_unix=down,reopen_unix=t,
                            ack_sample_unix=st[k] if k is not None else None,recovery_upper_s=max(0,st[k]-t) if k is not None else None,
                            recovery_lower_s=max(0,st[k-1]-t) if k is not None else None,censored=int(k is None)))
            down=None
    write(out/'tcp_recovery_metrics.csv',recovery,['rank','socket_id','local','peer','outage_start_unix','reopen_unix','ack_sample_unix','recovery_upper_s','recovery_lower_s','censored'])
    summary=dict(scope='trainer-owned peer TCP candidates, excludes rendezvous port; not verified NCCL-only',
        rank_statuses=statuses,monitor_complete=len(statuses)==4 and all(s.get('complete') for s in statuses),
        socket_count=len(by),interval_count=len(intervals),missing_sample_intervals=gaps,counter_resets=resets,
        totals=totals,retx_ratio_pct=100*totals['bytes_retrans']/totals['bytes_sent'] if totals['bytes_sent'] and totals['bytes_retrans'] is not None else None,
        recovery_count=len(recovery),round_count=len(rounds),
        note='Observed interval deltas only; boundary intervals, socket closure and failed samples can omit bytes. Round totals are conservative; no per-event timing. nstat is namespace-wide.')
    (out/'tcp_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='rank_statuses'},indent=2));return summary
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);a=ap.parse_args();analyze(a.run)
