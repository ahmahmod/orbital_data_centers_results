#!/usr/bin/env python3
"""E3_1 TCP R03: extract four-worker DiLoCo OFF/AWARE metrics, CSVs and figures.

Run from report_analysis_tcp/run_report.sh in the cloned results repository.
Requires matplotlib for figures (not for CSV). Do not use rank0-only Gossip
thresholds from e3_summary.json; recalculate from validation_aggregate.csv.
"""
import csv,json,pathlib,statistics,sys

HERE=pathlib.Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=pathlib.Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE
CSV=OUT/'csv';CSV.mkdir(parents=True,exist_ok=True)

def read(path):
    if not path.exists():return []
    with path.open(newline='') as f:return list(csv.DictReader(f))

def num(v):
    try:return float(v) if v not in (None,'') else None
    except (ValueError,TypeError):return None

def write(name,items):
    if not items:return
    keys=list(dict.fromkeys(k for r in items for k in r))
    with (CSV/name).open('w',newline='') as f:
        w=csv.DictWriter(f,keys,extrasaction='ignore')
        w.writeheader();w.writerows(items)

runs=[];pts=[];thresholds=[];operations=[];ages=[]
for tech in ('diloco',):
  for folder in sorted((ROOT/tech/'results').glob('E3_1_*_7500s_R03_*')):
    if not (folder/'e3_summary.json').exists():continue
    s=json.loads((folder/'e3_summary.json').read_text())
    mode=s['schedule_mode'];h=int(''.join(c for c in s['method'] if c.isdigit()))
    tag=f'{tech}_H{h}_{mode}'
    vals=[]
    for r in read(folder/'validation_aggregate.csv'):
      if r.get('complete')!='1' or r.get('within_horizon') not in ('1','',None):continue
      t=num(r.get('elapsed_s'));v=num(r.get('mean_accuracy'))
      if t is None or v is None:continue
      vals.append(dict(run=tag,technique=tech,H=h,mode=mode,elapsed_s=t,elapsed_min=t/60,
                       mean_accuracy_pct=v*100,step=r.get('step'),epoch=r.get('epoch'),
                       min_accuracy_pct=(num(r.get('min_accuracy')) or 0)*100,
                       max_accuracy_pct=(num(r.get('max_accuracy')) or 0)*100))
    vals.sort(key=lambda x:x['elapsed_s']);pts.extend(vals)
    write(tag+'_validation.csv',vals)
    times={}
    for target in (50,60,70):
      x=next((v['elapsed_s'] for v in vals if v['mean_accuracy_pct']>=target),None)
      times[target]=x
      thresholds.append(dict(run=tag,technique=tech,H=h,mode=mode,target_pct=target,
                             first_crossing_s=x,first_crossing_min=x/60 if x is not None else None))
    g=s.get('gossip_snapshot_metrics') or {}
    runs.append(dict(run=tag,technique=tech,H=h,mode=mode,run_success=s.get('run_success'),
                     training_success=s.get('training_process_success'),
                     complete_validation_count=len(vals),
                     peak_mean_accuracy_pct=max((v['mean_accuracy_pct'] for v in vals),default=None),
                     final_mean_accuracy_pct=vals[-1]['mean_accuracy_pct'] if vals else None,
                     final_validation_s=vals[-1]['elapsed_s'] if vals else None,
                     t50_s=times[50],t60_s=times[60],t70_s=times[70],
                     completed_operations=s.get('operation_completed_count'),
                     transport_outage_exposed=s.get('transport_outage_exposed_count'),
                     scheduled_outage_exposed=s.get('scheduled_outage_exposed_count'),
                     observed_failures=s.get('observed_failures'),
                     logical_GB=(s.get('completed_logical_bytes') or 0)/1e9,
                     deferral_mean_worker_s=(s.get('total_explicit_deferral_s') or 0)/4,
                     rendezvous_mean_worker_s=(s.get('total_rendezvous_wait_s') or 0)/4,
                     completed_snapshot_sends=g.get('completed_snapshot_sends'),
                     applied_snapshots=g.get('applied_snapshots'),
                     sender_queue_drops=g.get('sender_queue_drops'),
                     receiver_queue_drops=g.get('receiver_queue_drops'),
                     staleness_median_s=s.get('message_staleness_s_median'),
                     staleness_p95_s=s.get('message_staleness_s_p95'),
                     attributed_tcp_payload_GB=None))
    for op in read(folder/'e3_communication_operations.csv'):
      operations.append(dict(run=tag,technique=tech,H=h,mode=mode,
                             rank=op.get('rank'),comm_id=op.get('comm_id'),
                             status=op.get('status'),
                             ready_to_complete_s=num(op.get('ready_to_complete_s')),
                             comm_duration_s=num(op.get('comm_duration_s')),
                             defer_s=num(op.get('defer_s')),
                             rendezvous_wait_s=num(op.get('rendezvous_wait_s')),
                             transport_outage_exposed=op.get('transport_outage_exposed'),
                             logical_bytes=num(op.get('logical_bytes'))))
    for row in read(folder/'e3_message_staleness.csv'):
      ages.append(dict(run=tag,technique=tech,H=h,mode=mode,**row))
write('summary.csv',runs);write('validation_all.csv',pts)
write('time_to_accuracy.csv',thresholds)
write('communication_operations.csv',operations)
write('message_staleness.csv',ages)

# --- NEW R03 TCP analytical extension ---
# Accuracy output above is recalculated from *complete* exact-step 4-rank checkpoints.
# All TCP values are four-rank aggregates; per-rank raw socket states are optional Git-LFS files.
import os,math
from collections import defaultdict
trows=[];socket_state=[]
for r in runs:
    h=r['H'];mode=r['mode'];tag=r['run']
    found=list((ROOT/'diloco'/'results').glob(f'E3_1_diloco{h}_{mode}_*_7500s_R03_*'))
    if len(found)!=1:raise RuntimeError('Expected exactly one R03 matched run for '+tag)
    folder=found[0]
    cfg=json.loads((folder/'e2_run_config.json').read_text())
    status=json.loads((folder/'execution_status.json').read_text())
    tcp=json.loads((folder/'tcp_analysis'/'tcp_summary.json').read_text())
    if not status.get('completed_epochs_target') or not tcp.get('monitor_complete'):
        raise RuntimeError('Incomplete training or TCP instrumentation in '+tag)
    if cfg.get('trace_sha256')!='a7dbad1deea65af9fc379e39a30f664af4cd2eefc6cadb8f8cc5a03243e5d6ca':
        raise RuntimeError('Trace hash mismatch in '+tag)
    fins=status['trainer_completion']
    if len(fins)!=4 or not all(v.get('step')==35200 for v in fins.values()):
        raise RuntimeError('Missing four-worker 100-epoch completion markers: '+tag)
    lasts=[float(v['finished_unix'])-float(cfg['init_unix_s']) for v in fins.values()]
    tt=tcp['totals']
    r.update(epoch100_mean_worker_s=statistics.mean(lasts),epoch100_last_worker_s=max(lasts),
         tcp_sent_GB=tt['bytes_sent']/1e9,tcp_acked_GB=tt['bytes_acked']/1e9,
         tcp_received_GB=tt['bytes_received']/1e9,
         tcp_retrans_MB=tt['bytes_retrans']/1e6,
         tcp_retrans_MB_mean_worker=tt['bytes_retrans']/4e6,
         tcp_retrans_events=tt['total_retrans'],
         tcp_retrans_events_mean_worker=tt['total_retrans']/4,
         tcp_data_segments=tt['data_segs_out'],tcp_all_segments=tt['segs_out'],
         tcp_retx_ratio_pct=tcp['retx_ratio_pct'],
         tcp_recovery_cases=tcp['recovery_count'],
         tcp_socket_count=tcp['socket_count'],
         tcp_scope=tcp['scope'],
         paired_source_folder=str(folder.relative_to(ROOT)))
    trows.append(dict(run=tag,H=h,mode=mode,**{
       k:r[k] for k in ('tcp_sent_GB','tcp_acked_GB','tcp_received_GB','tcp_retrans_MB',
          'tcp_retrans_MB_mean_worker','tcp_retrans_events','tcp_retrans_events_mean_worker',
          'tcp_retx_ratio_pct','tcp_recovery_cases','tcp_data_segments','tcp_all_segments',
          'epoch100_mean_worker_s','epoch100_last_worker_s')}))
    if os.getenv('E3_SCAN_TCP_SOCKET_STATES','1')=='1':
      # socket_stats_rank*.csv must be *hydrated* Git-LFS objects, not pointer files.
      # Sampled RTO/backoff/cwnd values are TCP socket states, not RTO expiration counts.
      for rank in range(4):
        path=folder/'tcp_monitor'/f'socket_stats_rank{rank}.csv'
        if not path.exists() or path.stat().st_size<1000:continue
        samples=positive=0;ss_rto=ss_cwnd=0.;nrto=ncwnd=0
        with path.open(newline='') as raw:
          reader=csv.DictReader(raw)
          if 'backoff' not in (reader.fieldnames or []):continue
          for line in reader:
            backoff=num(line.get('backoff'))
            if backoff is not None:
                samples+=1
                if backoff>0:positive+=1
            rto=num(line.get('rto'));cwnd=num(line.get('cwnd'))
            if rto is not None and rto>=0:ss_rto+=rto;nrto+=1
            if cwnd is not None and cwnd>=0:ss_cwnd+=cwnd;ncwnd+=1
        if samples:
          socket_state.append(dict(run=tag,H=h,mode=mode,rank=rank,
                socket_sample_count=samples,
                backoff_positive_sample_pct=100*positive/samples,
                mean_sampled_rto=ss_rto/nrto if nrto else None,
                mean_sampled_cwnd=ss_cwnd/ncwnd if ncwnd else None,
                source='trainer-owned peer socket state samples'))
write('r03_run_metrics.csv',runs)
write('r03_tcp_metrics.csv',trows)
write('r03_tcp_backoff_rto_cwnd_per_worker.csv',socket_state)
print('Numeric CSV exports:',CSV,'; cases:',len(runs),'backoff source rank streams:',len(socket_state))
try:import matplotlib.pyplot as plt
except ImportError:
    print('Install matplotlib to generate figures; numeric CSVs remain available.')
    sys.exit(0)
C={'off':'#B15C58','aware':'#17839A'}
def save(name):
    plt.tight_layout()
    plt.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight')
    plt.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
    plt.close()

# 50/60/70 accuracy thresholds: strict four-worker mean validation.
fig,axes=plt.subplots(1,3,figsize=(12,3.8),sharey=True)
for ax,target in zip(axes,(50,60,70)):
    for i,h in enumerate((8,64)):
      for mode,shift in [('off',-.18),('aware',.18)]:
        row=next(x for x in thresholds if x['H']==h and x['mode']==mode and x['target_pct']==target)
        v=row['first_crossing_min']
        ax.barh(i+shift,v,.33,color=C[mode],label=mode.upper() if i==0 else None)
        ax.text(v+.5,i+shift,f'{v:.1f}',fontsize=8,va='center')
    ax.set_yticks([0,1],['DiLoCo-8','DiLoCo-64']);ax.invert_yaxis()
    ax.set(title=f'{target}% accuracy',xlabel='Elapsed minutes');ax.grid(axis='x',alpha=.15)
axes[0].legend(fontsize=8);fig.suptitle('Time to accuracy: four-worker mean, matched R03')
save('01_time_to_accuracy_50_60_70')

for h in (8,64):
    fig,ax=plt.subplots(figsize=(10.5,4.4))
    for mode in ('off','aware'):
      selected=sorted((x for x in pts if x['H']==h and x['mode']==mode),key=lambda x:x['elapsed_s'])
      ax.plot([x['elapsed_min'] for x in selected],
              [x['mean_accuracy_pct'] for x in selected],label=mode.upper(),color=C[mode],lw=1.6)
    for target in (50,60,70):ax.axhline(target,ls='--',color='gray',lw=.8,alpha=.55)
    ax.set(xlabel='Elapsed wall time (min)',ylabel='Four-worker mean validation accuracy (%)',
           title=f'DiLoCo-{h}: OFF versus AWARE',ylim=(0,82))
    ax.legend();ax.grid(alpha=.2)
    save(f'02_accuracy_H{h}')

def pair_bars(field,name,label):
    fig,ax=plt.subplots(figsize=(8,4))
    for i,h in enumerate((8,64)):
      for mode,shift in [('off',-.19),('aware',.19)]:
        r=next(x for x in runs if x['H']==h and x['mode']==mode)
        v=r[field];ax.bar(i+shift,v,.36,color=C[mode],label=mode.upper() if i==0 else None)
        ax.text(i+shift,v+max(.015*v,.00002),f'{v:,.3f}' if v<10 else f'{v:,.1f}',
                ha='center',fontsize=8)
    ax.set_xticks([0,1],['DiLoCo-8','DiLoCo-64'])
    ax.set_ylim(top=ax.get_ylim()[1]*1.18)
    ax.set(title=label,ylabel=label);ax.grid(axis='y',alpha=.2);ax.legend()
    save(name)
for field,name,label in [
    ('epoch100_last_worker_s','03_time_100_epochs_s','Time until last worker finishes 100 epochs (s)'),
    ('tcp_retrans_MB','04_tcp_retransmitted_MB','TCP retransmitted bytes (MB)'),
    ('tcp_retrans_events','05_tcp_retrans_events','TCP retransmission events'),
    ('tcp_sent_GB','06_tcp_sent_payload_GB','Observed TCP payload sent (GB)'),
    ('tcp_retx_ratio_pct','07_tcp_retrans_ratio','TCP retransmitted / sent (%)'),
    ('tcp_recovery_cases','08_tcp_recovery_cases','Observed TCP post-outage recovery cases')]:
    pair_bars(field,name,label)

if socket_state:
    fig,ax=plt.subplots(figsize=(8,4))
    for i,h in enumerate((8,64)):
      for mode,shift in [('off',-.19),('aware',.19)]:
        vals=[x['backoff_positive_sample_pct'] for x in socket_state
              if x['H']==h and x['mode']==mode]
        if vals:ax.bar(i+shift,statistics.mean(vals),.36,color=C[mode])
    ax.set_xticks([0,1],['DiLoCo-8','DiLoCo-64'])
    ax.set(title='Observed TCP backoff-positive socket samples',
           ylabel='Mean across four workers (%)');ax.grid(axis='y',alpha=.2)
    save('09_tcp_backoff_state')

# Export contact windows and plot per-worker directed contacts, rates and delays.
trace=read(ROOT/'traces'/'directed_trace_4workers.csv')
first=[x for x in trace if num(x.get('t_start_s')) is not None and num(x['t_start_s'])<3600]
write('r03_trace_one_hour_directed.csv',first)
edges={(0,1),(1,0),(1,2),(2,1),(2,3),(3,2),(3,0),(0,3)}
states={}
for r in first:
  a=int(r['src'].rsplit('-',1)[1])-1;b=int(r['dst'].rsplit('-',1)[1])-1
  states.setdefault((a,b),[]).append((float(r['t_start_s']),float(r['t_end_s']),int(r['available'])))
bound=sorted({float(x['t_start_s']) for x in first}|{float(x['t_end_s']) for x in first})
windows=[]
for a,b in zip(bound,bound[1:]):
    if all(any(s<=a and e>=b and flag for s,e,flag in states[z]) for z in edges):
        if windows and windows[-1]['end_s']==a:
            windows[-1]['end_s']=b;windows[-1]['duration_s']+=b-a
        else:windows.append(dict(begin_s=a,end_s=b,duration_s=b-a))
write('r03_ring_common_windows.csv',windows)

fig,axes=plt.subplots(4,1,figsize=(10,7),sharex=True)
for rank,ax in enumerate(axes):
    peers=[p for p in range(4) if p!=rank]
    for i,peer in enumerate(peers):
        for row in first:
            if row['src'].endswith(f'{rank+1:03}') and row['dst'].endswith(f'{peer+1:03}') and row['available']=='1':
                s=float(row['t_start_s'])/60;d=(float(row['t_end_s'])-float(row['t_start_s']))/60
                ax.broken_barh([(s,d)],(i-.32,.64),facecolors='#347EB3')
    ax.set_yticks(range(3),[f'W{rank+1}→W{p+1}' for p in peers])
    ax.set_ylim(-.5,2.6);ax.set_title(f'Worker {rank+1} outgoing contacts',loc='left',fontsize=10)
    ax.grid(axis='x',alpha=.2)
axes[-1].set(xlim=(0,60),xlabel='Minute within repeated 1-hour trace')
save('10_per_worker_directed_contacts')

fig,ax=plt.subplots(figsize=(10,2.3))
for hour in range(3):
  for w in windows:ax.broken_barh([(hour*60+w['begin_s']/60,w['duration_s']/60)],(.2,.6),facecolors='#398F72')
ax.set(xlim=(0,180),ylim=(0,1),xlabel='Minutes elapsed',
       title='Common bidirectional NCCL-ring contact opportunities')
ax.set_yticks([]);ax.grid(axis='x',alpha=.2)
save('11_common_ring_contacts')
print('Figures generated ->',OUT)


# Additional E1 reference CSV, capacity/delay and scheduler-flow figures.
# E1 is descriptive because training environment and validation cadence differ.
repo_root=HERE.parents[3]
e1_root=repo_root/'continuous_connectivity'/'diloco'/'results'
e1_rows=[]
for h,identifier in ((8,'E1_b_diloco_A2_H8_OLR0.3_OM0.9*'),(64,'E1_b_diloco_A1_H64_OLR0.3_OM0.9*')):
    matches=list(e1_root.glob(identifier))
    if len(matches)==1:
        folder=matches[0]
        summ=json.loads((folder/'summary.json').read_text())
        rows=read(folder/'validation_aggregate.csv')
        e1=dict(H=h,mode='E1',epoch100_s=summ['wall_training_s'],
                peak_rank0_validation_pct=100*summ['best_validation_accuracy_rank0'],
                source_directory=str(folder.relative_to(repo_root)))
        for threshold in (50,60,70):
            first=next((x for x in rows if num(x.get('mean_accuracy')) is not None
                      and num(x['mean_accuracy'])*100>=threshold),None)
            e1[f't{threshold}_s']=num(first.get('elapsed_s')) if first else None
        e1_rows.append(e1)
write('e1_continuous_reference.csv',e1_rows)
if len(e1_rows)==2:
    fig,ax=plt.subplots(figsize=(8,4))
    for i,h in enumerate((8,64)):
        e=next(x for x in e1_rows if x['H']==h)
        for j,(mode,color) in enumerate((('E1','#8B909B'),('off','#B15C58'),('aware','#17839A'))):
            value=(e['t70_s'] if mode=='E1' else next(x['t70_s'] for x in runs
                    if x['H']==h and x['mode']==mode))/60
            ax.bar(i+(j-1)*.25,value,.23,color=color,label=mode.upper() if i==0 else None)
    ax.set_xticks([0,1],['DiLoCo-8','DiLoCo-64'])
    ax.set(title='Time to 70%: E1 continuous versus E3 contact replay',
           ylabel='Elapsed training minutes')
    ax.legend();ax.grid(axis='y',alpha=.2)
    save('12_e1_vs_e3_time_to_70')

# Delay and capacity are actual trace values. Blank regions indicate outages.
try:import numpy as np
except ImportError:np=None
if np is not None:
    pair_labels=[];rates=[];delays=[]
    pairs=sorted({tuple(sorted((int(r['src'].rsplit('-',1)[1]),
                                int(r['dst'].rsplit('-',1)[1])))) for r in first})
    for a,b in pairs:
        pair_labels.append(f'S{a}↔S{b}')
        rr=[];dd=[]
        for minute in range(60):
            t=minute*60+30
            q=next((row for row in first if row['src'].endswith(f'{a:03}')
                   and row['dst'].endswith(f'{b:03}')
                   and num(row['t_start_s'])<=t<num(row['t_end_s'])),None)
            rate=num(q['rate_bps']) if q else 0
            rr.append(rate/1e9 if rate and rate>0 else np.nan)
            dd.append(num(q['prop_delay_ms']) if rate and rate>0 else np.nan)
        rates.append(rr);delays.append(dd)
    fig,axs=plt.subplots(1,2,figsize=(11,4.2),sharey=True)
    for ax,arr,name,limit in zip(axs,[rates,delays],['Contact capacity (Gbps)','Propagation delay (ms)'],[9.8,12]):
        im=ax.imshow(np.asarray(arr),aspect='auto',origin='upper',extent=[0,60,len(pairs),0],
                     vmin=0,vmax=limit)
        ax.set_yticks([i+.5 for i in range(len(pairs))],pair_labels)
        ax.set(title=name,xlabel='Minute in hour');fig.colorbar(im,ax=ax,shrink=.8)
    save('13_contact_capacity_delay')

from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
fig,ax=plt.subplots(figsize=(12,3.8))
ax.set(xlim=(0,12),ylim=(0,3.8));ax.axis('off')
steps=[('H-step local train','unchanged H'),('All ranks READY','frontend broker'),
       ('Check ring & ACKs','future contacts'),('Estimate batch K','time + safety'),
       ('GRANT or wait','K≤32'),('Execute K cycles','local + AllReduce'),
       ('DRAIN / repeat','update estimates')]
for i,(name,subtitle) in enumerate(steps):
    x=i*1.72+.05
    ax.add_patch(FancyBboxPatch((x,1.35),1.58,1.2,boxstyle='round,pad=.04',
                 facecolor='#E1EFF1' if i in (0,1,5,6) else '#EDE8F5',edgecolor='#4D7384'))
    ax.text(x+.79,2.2,name,ha='center',va='center',fontweight='bold',fontsize=8)
    ax.text(x+.79,1.75,subtitle,ha='center',va='center',fontsize=7)
    if i<6:ax.add_patch(FancyArrowPatch((x+1.58,1.95),(x+1.72,1.95),
                         arrowstyle='-|>',mutation_scale=12))
ax.text(6,.6,'When the predicted contact cannot accommodate K cycles, do not launch the collective; defer to a suitable window.',
        ha='center',fontsize=9)
ax.set_title('E3_1 DiLoCo adaptive contact-aware batch-grant mechanism')
save('14_aware_scheduler_flowchart')
print('E1 and contact-diagram source exports completed.')
