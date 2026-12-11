#!/usr/bin/env python3
"""E3_1 independent C1/C2 metrics. Never mislabel scheduled risks as observed failures.

Joins scheduler events to E2 validation/step/resource/replay telemetry. Missing
metrics stay null. E2's raw CSVs and existing figures are not overwritten.
"""
import csv,json,math,statistics,sys,re
from collections import defaultdict
from pathlib import Path

def rows(p):
    if not p.is_file():return []
    with p.open(newline='') as f:return list(csv.DictReader(f))
def num(x):
    try:
        if x is None or x=='':return None
        n=float(x)
        return n if math.isfinite(n) else None
    except (TypeError,ValueError):return None
def write(p,entries,columns):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        w.writeheader();w.writerows(entries)
def load(p):
    try:return json.loads(p.read_text())
    except (ValueError,OSError):return {}
def satellite_names(conf):
    """Rank -> satellite ID from the run's own node mapping (E3_2 orbital IDs).

    E3_1 synthetic traces used SAT-DEMO-00{rank+1}; keep that only as fallback.
    """
    mapping={}
    for n in conf.get('nodes') or []:
        try:mapping[int(n['rank'])]=n['sat']
        except (KeyError,TypeError,ValueError):pass
    return [mapping.get(r,f'SAT-DEMO-{r+1:03d}') for r in range(4)]
SATS=[f'SAT-DEMO-{r+1:03d}' for r in range(4)]
def windows(trace,rank,start,duration):
    satellite=SATS[rank]
    outages=[]
    for row in rows(trace):
        if row['src']!=satellite or int(row['available'])!=0:continue
        a=num(row['t_start_s']);b=num(row['t_end_s'])
        if a is not None and b is not None and a<duration and b>0:
            outages.append(dict(src=row['src'],dst=row['dst'],begin=start+max(0,a),end=start+min(duration,b)))
    return outages
def union(xs):
    ys=sorted((a,b) for a,b in xs if a is not None and b is not None and b>a)
    merged=[]
    for a,b in ys:
        if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
        else:merged.append((a,b))
    return merged
def invalid_anchor_steps(folder,config):
    """Steps whose anchor validation used the local replica's BatchNorm stats.

    Runs recorded before anchor_validation_bn='anchor_snapshot' scored the
    global anchor during adaptive-H local phases with diverged BN running
    statistics, which understates accuracy; drop those checkpoints.
    """
    if not config.get('adaptive_control') or config.get('anchor_validation_bn')=='anchor_snapshot':
        return set()
    bad=set()
    for rank in range(4):
        for r in rows(folder/f'validation_rank{rank}.csv'):
            if r.get('evaluated_model')=='global_anchor' and r.get('steps_since_global_sync') not in ('','0',None):
                bad.add(r.get('step'))
    return bad
def accuracy_series(folder):
    config=load(folder/'e2_run_config.json')
    # Local asynchronous Gossip evaluations are NOT globally simultaneous.
    # Use a fixed, reproducible rank for OFF/ON learning curves; preserve all
    # rank-local files independently for variance/step-aligned analysis.
    if str(config.get('method','')).startswith('gossip') and config.get('validation_schedule')!='every_step_checkpoint':
        rank0=rows(folder/'validation_rank0.csv')
        series=[(num(r.get('elapsed_s')),num(r.get('val_accuracy'))) for r in rank0]
        series=[x for x in series if None not in x]
        if series:return sorted(series),'async_gossip_rank0_local_validation'
    aggregate=rows(folder/'validation_aggregate.csv')
    if config.get('validation_schedule')=='every_step_checkpoint':
        aggregate=[r for r in aggregate if r.get('complete')=='1' and r.get('within_horizon')=='1']
        bad=invalid_anchor_steps(folder,config)
        if bad:aggregate=[r for r in aggregate if r.get('step') not in bad]
        return sorted((float(r['elapsed_s']),float(r['mean_accuracy'])) for r in aggregate), 'four_rank_exact_step_in_horizon'
    if aggregate:
        series=[(num(r.get('elapsed_s')),num(r.get('mean_accuracy'))) for r in aggregate]
        series=[x for x in series if None not in x]
        if series:return sorted(series), 'mean_global_or_worker_aggregate'
    rank0=rows(folder/'validation_rank0.csv')
    series=[(num(r.get('elapsed_s')),num(r.get('val_accuracy'))) for r in rank0]
    series=[x for x in series if None not in x]
    if series:return sorted(series),'rank0_validation'
    legacy=rows(folder/'validation.csv')
    series=[(num(r.get('elapsed_s')),num(r.get('val_accuracy') or r.get('accuracy'))) for r in legacy]
    return sorted(x for x in series if None not in x),'legacy_validation'
def resolve_trace(conf):
    """The exact replayed trace, also when analyzing away from Grid'5000.

    Runs record the absolute frontend path; aligned traces are build outputs
    (ignored by Git) that plan_config.py regenerates deterministically. Only a
    file whose SHA-256 matches the recorded one is used.
    """
    import hashlib
    want=conf.get('trace_sha256')
    raw=str(conf.get('trace_file') or '')
    here=Path(__file__).resolve().parent
    candidates=[Path(raw)] if raw else []
    if '/contact_aware_sched/E3_2/' in raw:
        candidates.append(here/raw.split('/contact_aware_sched/E3_2/',1)[1])
    m=re.search(r'traces/_aligned/([^/]+)/(\d+)h/directed_trace\.csv$',raw)
    for path in candidates:
        if not path.is_file() and m and path.parent.parent.parent.name=='_aligned':
            try:
                from plan_config import build_aligned
                build_aligned(m.group(1),int(m.group(2)))
            except Exception:
                pass
        if path.is_file() and (not want or hashlib.sha256(path.read_bytes()).hexdigest()==want):
            return path
    return None
def contact_union(trace,edges,horizon):
    """[start,end) trace-relative windows where every listed directed edge is up."""
    links={}
    for row in rows(trace):
        key=(row['src'],row['dst'])
        if key in edges:
            links.setdefault(key,[]).append((num(row['t_start_s']),num(row['t_end_s']),
                int(row['available'])==1 and (num(row['rate_bps']) or 0)>0))
    if set(links)!=set(edges):return None
    bounds=sorted({0.,horizon}|{t for v in links.values() for a,b,_ in v for t in (a,b) if t is not None and 0<t<horizon})
    out=[]
    for a,b in zip(bounds,bounds[1:]):
        mid=(a+b)/2
        if all(any(s<=mid<e and up for s,e,up in v) for v in links.values()):
            if out and abs(out[-1][1]-a)<1e-6:out[-1]=(out[-1][0],b)
            else:out.append((a,b))
    return out
def complement(windows,horizon):
    gaps=[];cursor=0.
    for a,b in windows:
        if a>cursor+1e-6:gaps.append((cursor,a))
        cursor=max(cursor,b)
    if cursor<horizon-1e-6:gaps.append((cursor,horizon))
    return gaps
def required_edges(conf):
    detected=(conf.get('nccl_topology') or {}).get('required_edges') or (conf.get('nccl_topology') or {}).get('detected_edges')
    if detected:return [(SATS[a],SATS[b]) for a,b in detected]
    ring=[]
    for i in range(4):ring+=[(SATS[i],SATS[(i+1)%4]),(SATS[(i+1)%4],SATS[i])]
    return ring
def communication_outages(trace,conf,t0,horizon):
    out={}
    if trace is None or not Path(trace).is_file():
        return {rank:[] for rank in range(4)}  # unknown plan: report no outage, never all-outage
    if str(conf.get('method','')).startswith('gossip'):
        for rank in range(4):
            right=(rank+1)%4
            w=contact_union(trace,[(SATS[rank],SATS[right]),(SATS[right],SATS[rank])],horizon)
            out[rank]=[] if w is None else [(t0+a,t0+b) for a,b in complement(w,horizon)]
        return out
    w=contact_union(trace,required_edges(conf),horizon)
    if w is None:return {rank:[] for rank in range(4)}
    gaps=[(t0+a,t0+b) for a,b in complement(w,horizon)]
    return {rank:gaps for rank in range(4)}
def quantiles(values):
    v=sorted(x for x in values if x is not None)
    if not v:return dict(n=0,median=None,p95=None,max=None,mean=None)
    return dict(n=len(v),median=statistics.median(v),p95=v[min(len(v)-1,max(0,math.ceil(.95*len(v))-1))],
                max=v[-1],mean=statistics.mean(v))
def energy_j(records,t0,t1):
    pts=sorted((num(r.get('unix_time_s')),num(r.get('gpu_power_w'))) for r in records)
    pts=[(t,p) for t,p in pts if t is not None and p is not None and t0<=t<=t1]
    return sum((b[0]-a[0])*(a[1]+b[1])/2 for a,b in zip(pts,pts[1:])) if len(pts)>1 else None
def control_metrics(folder,conf,t0,horizon,progress_rows,comm_outages,validation,targets):
    """Comparison metrics for fixed-H AWARE vs adaptive-H / hierarchical control."""
    end=t0+horizon
    out={}
    # 1. Where wall time goes (per-rank means; seconds within the horizon).
    breakdown=[]
    for rank in range(4):
        rs=progress_rows[rank]
        def total(key):
            vals=[num(r.get(key)) for r in rs]
            vals=[v for v in vals if v is not None]
            return sum(vals) if vals else None
        val=[num(r.get('val_s')) for r in rows(folder/f'validation_rank{rank}.csv')
             if (num(r.get('unix_time_s')) or 0)<=end]
        times=[num(r.get('unix_time_s') or r.get('unix_s')) for r in rs]
        times=[t for t in times if t is not None]
        span=(max(times)-t0) if times else None
        in_out=sum(any(a<=t<b for a,b in comm_outages[rank]) for t in times)
        breakdown.append(dict(rank=rank,compute_s=total('compute_s'),gate_wait_s=total('gate_wait_s'),
            sync_s=total('sync_s'),intra_sync_s=total('intra_sync_s'),step_wall_s=total('step_wall_s'),
            validation_s=sum(v for v in val if v is not None),active_span_s=span,
            optimizer_steps=len(times),steps_in_comm_outage=in_out,
            steps_in_contact=len(times)-in_out))
    write(folder/'e3_time_breakdown.csv',breakdown,list(breakdown[0]))
    def mean(key):
        v=[b[key] for b in breakdown if b[key] is not None]
        return statistics.mean(v) if v else None
    out['mean_rank_compute_s']=mean('compute_s')
    out['mean_rank_gate_wait_s']=mean('gate_wait_s')
    out['mean_rank_sync_s']=mean('sync_s')
    out['mean_rank_intra_sync_s']=mean('intra_sync_s')
    out['mean_rank_validation_s']=mean('validation_s')
    out['compute_fraction_of_active_span']=(statistics.mean(b['compute_s']/b['active_span_s'] for b in breakdown
        if b['compute_s'] is not None and b['active_span_s']) if any(b['compute_s'] is not None and b['active_span_s'] for b in breakdown) else None)
    out['gate_wait_fraction_of_active_span']=(statistics.mean(b['gate_wait_s']/b['active_span_s'] for b in breakdown
        if b['gate_wait_s'] is not None and b['active_span_s']) if any(b['gate_wait_s'] is not None and b['active_span_s'] for b in breakdown) else None)
    steps=sum(b['optimizer_steps'] for b in breakdown)
    out['optimizer_steps_in_comm_outage']=sum(b['steps_in_comm_outage'] for b in breakdown)
    out['fraction_of_steps_in_comm_outage']=out['optimizer_steps_in_comm_outage']/steps if steps else None
    outage_s=sum(b-a for a,b in comm_outages[0]) if comm_outages.get(0) else 0.
    out['comm_outage_s']=outage_s
    out['comm_contact_s']=horizon-outage_s
    # 2. DiLoCo rounds: effective H, sync gaps, client drift, local decisions.
    rr=[r for rank in range(4) for r in rows(folder/f'diloco_rounds_rank{rank}.csv')]
    glob=[r for r in rr if r.get('kind')=='global' and (num(r.get('unix_s')) or 0)<=end]
    out['global_syncs_per_rank']=len(glob)/4 if rr else None
    out['intra_plane_syncs_per_rank']=sum(r.get('kind')=='intra' for r in rr)/4 if rr else None
    out['defer_local_decisions']=sum(r.get('kind')=='defer_local' and r.get('rank')=='0' for r in rr) if rr else None
    out['effective_global_H']=quantiles([num(r.get('effective_global_H')) for r in glob if r.get('rank')=='0'])
    stamps=sorted(num(r['unix_s']) for r in glob if r.get('rank')=='0' and num(r.get('unix_s')) is not None)
    out['global_sync_gap_s']=quantiles([b-a for a,b in zip(stamps,stamps[1:])])
    out['relative_client_drift']=quantiles([num(r.get('relative_drift')) for r in glob])
    out['global_comm_s']=quantiles([num(r.get('comm_s')) for r in glob])
    # 3. Contact utilization: ring contact windows that carried >=1 global sync.
    contacts=complement(sorted((a-t0,b-t0) for a,b in comm_outages.get(0,[])),horizon) if comm_outages.get(0) is not None else []
    used=sum(any(t0+a<=t<t0+b for t in stamps) for a,b in contacts)
    out['contact_windows_total']=len(contacts)
    out['contact_windows_with_global_sync']=used if rr else None
    # 4. Accuracy at fixed fractions of the horizon and area under the curve.
    at={}
    for frac in (.25,.5,.75,1.):
        prior=[acc for t,acc in validation if t<=frac*horizon]
        at[str(int(frac*100))]=prior[-1] if prior else None
    out['accuracy_at_horizon_pct']=at
    area=0.;prev_t=0.;prev_a=validation[0][1] if validation else None
    for t,acc in validation:
        if t>horizon:break
        if prev_a is not None:area+=(t-prev_t)*prev_a
        prev_t,prev_a=t,acc
    if prev_a is not None:area+=(horizon-prev_t)*prev_a
    out['accuracy_time_area_normalized']=area/horizon if validation else None
    # 5. GPU energy (sampled nvidia-smi power), total and to accuracy targets.
    resources={rank:[r for r in rows(folder/f'resources_rank{rank}.csv') if r.get('status','ok')=='ok'] for rank in range(4)}
    per=[energy_j(resources[r],t0,end) for r in range(4)]
    out['gpu_energy_j_total']=sum(per) if all(x is not None for x in per) else None
    out['gpu_energy_j_to_target']={k:(sum(energy_j(resources[r],t0,t0+v) or 0 for r in range(4)) if v is not None else None)
                                   for k,v in targets.items()}
    out['note']=('compute_s=h2d+forward+backward+optimizer (DDP excludes backward, which overlaps NCCL); '
                 'gate_wait_s=time blocked in contact admission; energy integrates sampled GPU power.')
    return out
def metrics(folder):
    conf=load(folder/'e2_run_config.json')
    if not conf:raise ValueError('Missing E2/E3 run configuration in '+str(folder))
    t0=num(conf.get('init_unix_s'))
    if t0 is None:raise ValueError('Missing shared start time')
    horizon=num(conf.get('duration_s')) or 3600.
    censor=conf.get('validation_schedule')=='every_step_checkpoint'
    cutoff=t0+horizon
    trace=resolve_trace(conf) or Path(__file__).resolve().parent/'traces/directed_trace_4workers.csv'
    SATS[:]=satellite_names(conf)
    scheduler=[]
    for rank in range(4):scheduler.extend(rows(folder/f'e3_scheduler_decisions_rank{rank}.csv'))
    operations={}
    for e in scheduler:
        cid=e.get('comm_id')
        if not cid:continue
        rec=operations.setdefault(cid,dict(comm_id=cid,rank=e['rank'],method=e.get('method'),
            scope=e.get('scope',''),step=e.get('current_step',''),peer_rank=e.get('peer_rank',''),
            ready_unix=None,start_unix=None,complete_unix=None,apply_unix=None,
            logical_bytes=num(e.get('logical_bytes')) or 0,
            defer_s=0,reported_staleness_s=None,reported_staleness_steps=None,
            status='unknown',rendezvous_wait_s=0,gate_tag='main'))
        action=e.get('scheduler_action','')
        rec['scope']=e.get('scope') or rec['scope']
        if action=='start' and e.get('current_step') not in ('',None):rec['step']=e['current_step']
        if (e.get('note') or '').startswith('gate_tag='):
            rec['gate_tag']=(e.get('note') or '').split('=',1)[1]
        rec['ready_unix']=num(e.get('comm_ready_unix')) or rec['ready_unix']
        rec['start_unix']=num(e.get('comm_start_unix')) or rec['start_unix']
        rec['complete_unix']=num(e.get('comm_complete_unix')) or rec['complete_unix']
        rec['apply_unix']=num(e.get('model_apply_unix')) or rec['apply_unix']
        rec['defer_s']=max(rec['defer_s'],num(e.get('defer_duration_s')) or 0)
        rec['rendezvous_wait_s']=max(rec['rendezvous_wait_s'],num(e.get('rendezvous_wait_s')) or 0)
        rec['logical_bytes']=max(rec['logical_bytes'],num(e.get('logical_bytes')) or 0)
        if action in ('complete','callback_observed'):rec['status']=e.get('communication_status') or 'completed'
        elif action=='failure':rec['status']=e.get('communication_status') or 'failed'
        elif action=='unavailable':rec['status']='not_started_no_window'
        elif action=='defer' and rec['status']=='unknown':rec['status']='deferred_unresolved'
        elif action=='start' and rec['status']=='unknown':rec['status']='started_unresolved'
    if censor:
        # Final drain/stop-vote traffic remains in raw CSVs. Censor training
        # operations at the trace horizon, not the later cleanup deadline.
        for cid,op in list(operations.items()):
            if op['gate_tag']=='terminal_vote' or (op['ready_unix'] is not None and op['ready_unix']>=cutoff):
                del operations[cid];continue
            if op['complete_unix'] is not None and op['complete_unix']>cutoff:
                op['complete_unix']=None
                op['status']='censored_at_horizon'
            if op['apply_unix'] is not None and op['apply_unix']>cutoff:
                op['apply_unix']=None
    # E2 direct event logs provide exception / timeout indicators (not IPC statuses).
    legacy=[]
    for rank in range(4):legacy.extend(rows(folder/f'e2_events_rank{rank}.csv'))
    failed=[r for r in legacy if r.get('event') in ('run_failed','comm_error')]
    timeout_events=[r for r in failed if any(x in (r.get('detail','').lower()) for x in ('timeout','timed out','watchdog'))]
    watchdog=set()
    for rank in range(4):
        path=folder/f'train_rank{rank}.log'
        if not path.is_file():continue
        with path.open(errors='replace') as fp:
            for line in fp:
                if 'Watchdog caught collective operation timeout' in line:
                    seq=re.search(r'SeqNum=(\d+)',line)
                    watchdog.add((rank,seq.group(1) if seq else 'unknown'))
    progress_rows={}
    all_progress=[]
    for rank in range(4):
        progress=rows(folder/f'steps_rank{rank}.csv')
        if censor:
            progress=[r for r in progress if (num(r.get('unix_time_s') or r.get('unix_s')) or float('inf'))<=cutoff]
        progress_rows[rank]=progress
        for row in progress:
            stamp=num(row.get('unix_time_s') or row.get('unix_s'))
            if stamp is not None:all_progress.append((rank,stamp,num(row.get('step'))))
    completions=[op for op in operations.values() if op['complete_unix'] is not None]
    training_ops=[op for op in operations.values() if not op['gate_tag'].startswith(('preval_','postval_'))]
    training_completions=[op for op in training_ops if op['complete_unix'] is not None]
    outages={rank:windows(trace,rank,t0,horizon) for rank in range(4)}
    # Preserve legacy all-pair outage-onset metric; add true interval overlap
    # on the verified transport-edge union as a separate, nullable metric.
    topology=conf.get('nccl_topology') or {}
    detected=topology.get('detected_edges') or []
    transport_edges={(SATS[a],SATS[b]) for a,b in detected}
    transport_risk=0;transport_attempted=0
    detailed=[];risk=0;attempted=0
    for op in operations.values():
        rank=int(op['rank']);beg=op['start_unix'];end=op['complete_unix']
        src=SATS[rank]
        if op['scope']=='collective':
            relevant=[o for rank_events in outages.values() for o in rank_events]
        else:
            relevant=[o for o in outages[rank] if
                      op['peer_rank']!='' and o['dst']==SATS[int(op["peer_rank"])]]
        exposed=bool(beg is not None and any(o['begin']>=beg and (end is None or o['begin']<end) for o in relevant))
        # Exposure indicates *risk*, not confirmed failed traffic.
        if beg is not None:
            attempted+=1
            risk+=int(exposed)
        transport_exposed=None
        if transport_edges and op['scope']=='collective' and beg is not None and end is not None:
            transport_exposed=int(any((o['src'],o['dst']) in transport_edges and o['begin']<end and o['end']>beg for o in relevant))
            transport_attempted+=1
            transport_risk+=transport_exposed
        elif conf.get('sync_transport')=='native_gloo' and op['scope']=='peer' and op['peer_rank']!='' and beg is not None and end is not None:
            dst=SATS[int(op["peer_rank"])]
            pair={(src,dst),(dst,src)}
            transport_exposed=int(any((o['src'],o['dst']) in pair and o['begin']<end and o['end']>beg
                for events in outages.values() for o in events))
            transport_attempted+=1
            transport_risk+=transport_exposed
        comm_duration=max(0,end-beg) if end is not None and beg is not None else None
        wall_wait=max(0,end-op['ready_unix']) if end is not None and op['ready_unix'] is not None else None
        detailed.append(dict(**op,comm_duration_s=comm_duration,ready_to_complete_s=wall_wait,
                      exposed_to_scheduled_outage=int(exposed),transport_outage_exposed=transport_exposed))
    fieldnames=list(detailed[0]) if detailed else ['comm_id','rank','method','scope','step','peer_rank','ready_unix','start_unix','complete_unix','apply_unix','logical_bytes','defer_s','reported_staleness_s','reported_staleness_steps','status','rendezvous_wait_s','comm_duration_s','ready_to_complete_s','exposed_to_scheduled_outage','transport_outage_exposed']
    write(folder/'e3_communication_operations.csv',detailed,fieldnames)
    # Outages that actually block this method's communication: the ring/ACK
    # edges NCCL uses (all ranks), or the Gossip sender's own peer pair. The
    # older "any outgoing link down" union covers the whole run on plans with
    # a permanently disconnected pair (geo13/45/61: rank 0-2), so it is kept
    # only as a legacy figure.
    comm_outages=communication_outages(trace,conf,t0,horizon)
    legacy_steps=0
    for rank in range(4):
        times=[num(r.get('unix_time_s') or r.get('unix_s')) for r in progress_rows[rank]]
        for begin,end in union([(o['begin'],o['end']) for o in outages[rank]]):
            legacy_steps+=sum(begin<=t<end for t in times if t is not None)
    outage_progress=[]
    for rank in range(4):
        own=progress_rows[rank]
        active=comm_outages[rank]
        step_times=[num(r.get('unix_time_s') or r.get('unix_s')) for r in own]
        for begin,end in active:
            n=sum(begin<=t<end for t in step_times if t is not None)
            outage_progress.append(dict(rank=rank,outage_start_unix=begin,outage_end_unix=end,
                        completed_optimizer_steps=n,measurement_scope='communication-relevant outage (NCCL ring/ACK edges or Gossip peer pair)'))
    write(folder/'e3_outage_progress.csv',outage_progress,
        ['rank','outage_start_unix','outage_end_unix','completed_optimizer_steps','measurement_scope'])
    recoveries=[]
    for rank in range(4):
        timestamps=sorted(c['complete_unix'] for c in completions if int(c['rank'])==rank)
        for a,b in comm_outages[rank]:
            follow=next((t for t in timestamps if t>=b),None)
            recoveries.append(dict(rank=rank,outage_end_unix=b,first_success_unix=follow,
                         recovery_time_s=follow-b if follow is not None else None,
                         recovery_observed=follow is not None,
                         scope='rank-level completed operation; not per-link transport recovery'))
    write(folder/'e3_recovery.csv',recoveries,
        ['rank','outage_end_unix','first_success_unix','recovery_time_s','recovery_observed','scope'])
    # C2: Model age from gossip sender snapshot-ready and receiver mixing event.
    sends={}
    for rank in range(4):
        for event in rows(folder/f'e3_scheduler_decisions_rank{rank}.csv'):
            if event.get('scope')=='peer' and event.get('scheduler_action') in ('start','defer'):
                k=(rank,num(event.get('sender_model_version')))
                when=num(event.get('message_created_unix'))
                if when is not None:sends[k]=min(when,sends.get(k,when))
    ages=[]
    for event in legacy:
        if event.get('event')!='model_apply' or not event.get('method','').startswith('gossip'):continue
        detail=dict(x.split('=',1) for x in event.get('detail','').split(';') if '=' in x)
        rec_rank=int(event['rank']);sender=num(detail.get('gossip_from_rank'))
        version=num(detail.get('received_version'))
        applied=num(event.get('unix_s'))
        if sender is None or version is None or applied is None:continue
        created=sends.get((int(sender),version))
        age=applied-created if created is not None else None
        ages.append(dict(rank=rec_rank,sender_rank=int(sender),sender_step=version,
                         receiver_step_at_apply=num(event.get('step')),model_apply_unix=applied,
                         message_created_unix=created,message_age_s=max(0,age) if age is not None else None,
                         message_age_steps=(num(event.get('step'))-version) if num(event.get('step')) is not None else None))
    write(folder/'e3_message_staleness.csv',ages,
        ['rank','sender_rank','sender_step','receiver_step_at_apply','model_apply_unix','message_created_unix','message_age_s','message_age_steps'])
    # A network-wide NIC counter is NOT equivalent to per-message TCP payload.
    network=[];idle=[]
    for rank in range(4):
        records=rows(folder/f'resources_rank{rank}.csv')
        ok=[r for r in records if r.get('status','ok')=='ok']
        tx=[num(r.get('tx_bytes_node')) for r in ok]
        rx=[num(r.get('rx_bytes_node')) for r in ok]
        tx=[x for x in tx if x is not None];rx=[x for x in rx if x is not None]
        network.append(dict(rank=rank,nic_tx_delta_bytes=max(0,tx[-1]-tx[0]) if len(tx)>1 else None,
                            nic_rx_delta_bytes=max(0,rx[-1]-rx[0]) if len(rx)>1 else None,
                            note='node-global NIC counters; not attributable to training process'))
        outwindows=comm_outages[rank]
        outage_samples=[num(r.get('gpu_util_pct')) for r in ok if any(
            a<=float(r.get('unix_time_s','nan'))<b for a,b in outwindows)]
        outage_samples=[v for v in outage_samples if v is not None]
        idle.append(dict(rank=rank,monitored_outage_samples=len(outage_samples),
                         gpu_idle_during_outage_pct=100*sum(v<10 for v in outage_samples)/len(outage_samples) if outage_samples else None,
                         idle_threshold_gpu_util_pct=10,
                         note='sampled GPU utilization proxy; not exclusive communication blocking'))
    write(folder/'e3_network_counters.csv',network,['rank','nic_tx_delta_bytes','nic_rx_delta_bytes','note'])
    write(folder/'e3_gpu_outage_idle.csv',idle,
          ['rank','monitored_outage_samples','gpu_idle_during_outage_pct','idle_threshold_gpu_util_pct','note'])
    # Effective communication interval is the number of optimizer steps between
    # successive completed application-level exchanges of a worker.
    actual_intervals=[]
    for rank in range(4):
        completed_for_rank=sorted(
            [(num(x['step']),x['complete_unix']) for x in completions
              if int(x['rank'])==rank and num(x['step']) is not None
              and not (str(x['method']).startswith('gossip') and x['scope']=='collective')],
            key=lambda x:x[1])
        for prev,next_ in zip(completed_for_rank,completed_for_rank[1:]):
            actual_intervals.append(dict(rank=rank,previous_step=int(prev[0]),
                  completed_step=int(next_[0]),actual_H=int(next_[0]-prev[0]),
                  complete_unix=next_[1]))
    write(folder/'e3_effective_H.csv',actual_intervals,
          ['rank','previous_step','completed_step','actual_H','complete_unix'])
    validation,kind=accuracy_series(folder)
    if censor:validation=[(t,a) for t,a in validation if t<=horizon]
    targets={}
    for threshold in (0.5,0.6,0.7):
        found=next((t for t,acc in validation if acc>=threshold),None)
        targets[str(int(threshold*100))]=found
    # For each accuracy milestone, count only successful application payloads
    # completed by that milestone; no unobserved TCP bytes are imputed.
    bytes_to_target={}
    for threshold,elapsed in targets.items():
        if elapsed is None:bytes_to_target[threshold]=None
        else:bytes_to_target[threshold]=sum(op['logical_bytes'] for op in completions
                                                  if op['complete_unix']<=t0+elapsed)
    synced=sorted(x['complete_unix'] for x in completions)
    agevals=sorted(x['message_age_s'] for x in ages if x['message_age_s'] is not None)
    def pct(v,q):
        if not v:return None
        return v[min(len(v)-1,max(0,math.ceil(q*len(v))-1))]
    gossip_stats=None
    if str(conf.get('method','')).startswith('gossip'):
        gossip_stats=dict(submitted_snapshots=sum(e.get('event')=='comm_ready' for e in legacy),
            skipped_busy_snapshots=sum(e.get('event')=='comm_skipped_busy' for e in legacy),
            sender_queue_drops=sum(e.get('event')=='outbox_drop' for e in legacy),
             receiver_queue_drops=sum(e.get('event')=='inbox_drop' for e in legacy),
            applied_snapshots=sum(e.get('event')=='model_apply' for e in legacy),
            completed_snapshot_sends=len(training_completions),
            note='Host-side completed sends are distinct from received or applied model snapshots.')
    execution=load(folder/'execution_status.json')
    summary=dict(method=conf.get('method'),schedule_mode=conf.get('schedule_mode','off'),
       sync_transport=conf.get('sync_transport'),
       measurement_horizon_censored=censor,
       gossip_snapshot_metrics=gossip_stats,
       run_success=execution.get('success'),failure_reasons=execution.get('failures',[]),
       trace_sha256=conf.get('trace_sha256'),start_unix=t0,duration_s=horizon,
       operation_count=len(detailed),operation_started_count=attempted,
       training_communication_count=len(training_ops),
       training_communication_completed=len(training_completions),
       validation_barrier_operation_count=len(detailed)-len(training_ops),
       operation_completed_count=len(completions),scheduled_outage_exposed_count=risk,
       scheduled_outage_exposure_rate=risk/attempted if attempted else None,
       transport_outage_exposed_count=transport_risk if transport_attempted else None,
       transport_outage_exposure_rate=transport_risk/transport_attempted if transport_attempted else None,
       transport_outage_attempted_count=transport_attempted if transport_edges or conf.get('sync_transport')=='native_gloo' else None,
       transport_exposure_note='Completed operation interval overlap on verified NCCL ring/ACK edges or Gloo peer data/ACK edges; risk not failure.',
       observed_failures=max(len(failed),len(watchdog)),observed_timeout_events=max(len(timeout_events),len(watchdog)),
       nccl_watchdog_timeout_rank_sequences=len(watchdog),
       timeout_count_note='Lower bound: maximum of event-log timeout count and distinct NCCL watchdog rank/sequence reports; avoids counting duplicated logs twice.',
       training_process_success=execution.get('training_process_success'),
       tcp_monitor_complete=execution.get('tcp_monitor_complete'),
       measurement_success=execution.get('measurement_success'),
       tcp_monitor_failures=execution.get('tcp_monitor_failures',[]),
       completed_epochs_target=execution.get('completed_epochs_target'),
       total_explicit_deferral_s=sum(x['defer_s'] for x in detailed),
       total_rendezvous_wait_s=sum(x['rendezvous_wait_s'] for x in detailed),
       completed_logical_bytes=sum(x['logical_bytes'] for x in completions),
       logical_bytes_to_target=bytes_to_target,
       actual_H_median=statistics.median(x['actual_H'] for x in actual_intervals) if actual_intervals else None,
       actual_H_range=[min(x['actual_H'] for x in actual_intervals),max(x['actual_H'] for x in actual_intervals)] if actual_intervals else None,
       useful_contact_utilization=None,
       useful_contact_utilization_note='Requires observed attributable on-wire bytes and per-link applied capacity; E2 logical collective sizes are not on-wire volume.',
       successful_transmission_count=len(completions),
       observed_tcp_bytes=None,observed_tcp_bytes_note='No validated per-flow TCP aggregation in this summary; see E2 socket monitoring',
       per_rank_nic_counters=network,
       time_to_accuracy_s=targets,validation_scope=kind,
       final_observed_accuracy=validation[-1][1] if validation else None,
       final_validation_elapsed_s=validation[-1][0] if validation else None,
       total_logged_optimizer_steps=sum(len(x) for x in progress_rows.values()),
       local_steps_during_union_outages=sum(x['completed_optimizer_steps'] for x in outage_progress),
       local_steps_during_union_outages_note='Communication-relevant outages (ring/ACK edges; Gossip peer pair). Legacy any-link union in local_steps_during_any_link_outage.',
       local_steps_during_any_link_outage=legacy_steps,
       adaptive_control=conf.get('adaptive_control'),
       excluded_local_phase_validations=sorted(int(x) for x in invalid_anchor_steps(folder,conf)),
       adaptive_control_metrics=control_metrics(folder,conf,t0,horizon,progress_rows,comm_outages,validation,targets),
       message_staleness_s_median=statistics.median(agevals) if agevals else None,
       message_staleness_s_p95=pct(agevals,0.95),
       communication_blocked_s_note='E2 ready->complete is NOT pure communication idle; E3 deferral is separately recorded',
       interruption_note='Exposed to scheduled outage is a timestamp overlap risk, NOT a confirmed failed collective.',
       recovery_note='Post-outage first completed rank-level communication; missing observations are censored',
       scheduler_latency_note='Peer deferral and NCCL coordination waits are logged separately')
    (folder/'e3_summary.json').write_text(json.dumps(summary,indent=2))
    return summary
def plot(folder):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:return
    out=folder/'e3_plots';out.mkdir(exist_ok=True)
    series,_=accuracy_series(folder)
    conf=load(folder/'e2_run_config.json')
    if conf.get('validation_schedule')=='every_step_checkpoint':
        series=[(t,a) for t,a in series if t<=float(conf['duration_s'])]
    if series:
        fig,ax=plt.subplots(figsize=(9,4))
        ax.plot([t/60 for t,a in series],[100*a for t,a in series],marker='o',markersize=3)
        for t in (50,60,70):ax.axhline(t,linestyle=':',linewidth=.8)
        ax.set(xlabel='Elapsed training time (min)',ylabel='Validation accuracy (%)',title='E3_1 learning progress')
        ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'accuracy_vs_time.png',dpi=150);plt.close(fig)
    events=rows(folder/'e3_communication_operations.csv')
    xs=[num(r['ready_unix']) for r in events if num(r.get('ready_unix')) is not None]
    if xs:
        start=min(xs);fig,ax=plt.subplots(figsize=(9,4))
        for r in events:
            st=num(r.get('start_unix'));end=num(r.get('complete_unix'))
            if st is not None and end is not None:ax.plot([(st-start)/60,(end-start)/60],[int(r['rank'])]*2)
        ax.set(xlabel='Time since first communication readiness (min)',ylabel='Worker rank',title='Completed communication intervals')
        ax.grid(alpha=.3);fig.tight_layout();fig.savefig(out/'communication_timeline.png',dpi=150);plt.close(fig)
def main():
    if len(sys.argv)!=2:raise SystemExit('Usage: python3 e3_analyze.py RESULTS_DIR')
    folder=Path(sys.argv[1]);summary=metrics(folder)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

