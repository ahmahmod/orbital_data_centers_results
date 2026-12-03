#!/usr/bin/env python3
"""E3_1: export 4-worker OFF/AWARE metrics, numerical CSVs, and figures.

Run from report_analysis/run_e3_report.sh in the cloned results repository.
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
for tech in ('diloco','gossip'):
  for folder in sorted((ROOT/tech/'results').glob('E3_1_*')):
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
print('CSV data exported for',len(runs),'runs ->',CSV)
try:import matplotlib.pyplot as plt
except ImportError:
  print('matplotlib unavailable; numeric CSVs remain available')
  sys.exit(0)
C={'off':'#B15C58','aware':'#17839A'}
def save(name):
  plt.tight_layout()
  plt.savefig(OUT/(name+'.png'),dpi=200,bbox_inches='tight')
  plt.savefig(OUT/(name+'.pdf'),bbox_inches='tight')
  plt.close()
for tech in ('diloco','gossip'):
  for h in (8,64):
    fig,ax=plt.subplots(figsize=(9,4.6))
    for mode in ('off','aware'):
      p=[v for v in pts if v['technique']==tech and v['H']==h and v['mode']==mode]
      ax.plot([v['elapsed_min'] for v in p],[v['mean_accuracy_pct'] for v in p],
              label=mode.upper(),linewidth=1.8,color=C[mode])
    for y in (50,60,70):ax.axhline(y,ls='--',linewidth=.9,alpha=.5,label=str(y)+'%')
    ax.set(title=f'{tech.title()} H{h}: OFF vs AWARE (4-worker mean)',
           xlabel='Elapsed training wall time (min)',ylabel='Validation accuracy (%)',
           ylim=(0,82))
    ax.legend(ncol=2);ax.grid(alpha=.2)
    save(f'{tech}_H{h}_accuracy')
  fig,axes=plt.subplots(1,3,figsize=(11.5,4),sharey=True)
  for ax,target in zip(axes,(50,60,70)):
    x=[q for q in thresholds if q['technique']==tech and q['target_pct']==target]
    ax.barh([f"H{q['H']} {q['mode']}" for q in x],
            [q['first_crossing_min'] or 0 for q in x],
            color=[C[q['mode']] for q in x])
    ax.invert_yaxis();ax.set(title=str(target)+'% target',xlabel='Minutes')
    ax.grid(axis='x',alpha=.2)
  fig.suptitle(tech.title()+' time-to-accuracy (mean of 4 workers)')
  save(f'{tech}_time_to_accuracy')
def grouped(metric,name,title,unit):
  order=[('diloco',8),('diloco',64),('gossip',8),('gossip',64)]
  fig,ax=plt.subplots(figsize=(10.5,4.3))
  for mode,offset in [('off',-.18),('aware',.18)]:
    v=[next((q.get(metric) for q in runs if
             (q['technique'],q['H'],q['mode'])==(t,h,mode)),None) for t,h in order]
    ax.bar([i+offset for i in range(4)],
           [x if x is not None else 0 for x in v],.35,
           label=mode.upper(),color=C[mode])
  ax.set_xticks(range(4),[f'{t.title()} H{h}' for t,h in order])
  ax.set(title=title,ylabel=unit);ax.legend();ax.grid(axis='y',alpha=.2)
  save(name)
for metric,name,title,unit in [
  ('transport_outage_exposed','outage_exposure','Outage-overlapping completed operations (risk, not failure)','Rank-level events'),
  ('deferral_mean_worker_s','scheduling_deferral','Explicit deferral per worker','Accumulated seconds'),
  ('rendezvous_mean_worker_s','rendezvous_overhead','Coordination waiting per worker','Accumulated seconds'),
  ('logical_GB','logical_volume','Completed logical model traffic (NOT TCP wire bytes)','GB')
]:grouped(metric,name,title,unit)
for metric,name,title in [
  ('completed_snapshot_sends','gossip_completed_sends','Gossip completed sends'),
  ('applied_snapshots','gossip_applied','Gossip received snapshots applied'),
  ('sender_queue_drops','gossip_sender_drops','Gossip sender queue drops'),
  ('staleness_p95_s','gossip_staleness','Gossip p95 model age (seconds)')
]:
  q=[v for v in runs if v['technique']=='gossip']
  fig,ax=plt.subplots(figsize=(8,4))
  ax.bar([f"H{v['H']} {v['mode']}" for v in q],[v.get(metric) or 0 for v in q],
         color=[C[v['mode']] for v in q])
  ax.set_title(title);ax.grid(axis='y',alpha=.2);save(name)
for h in (8,64):
  fig,ax=plt.subplots(figsize=(8,4));series=[]
  for mode in ('off','aware'):
    vals=sorted(v['ready_to_complete_s'] for v in operations
                if v['technique']=='diloco' and v['H']==h and v['mode']==mode
                and v['ready_to_complete_s'] is not None and v['ready_to_complete_s']>=0)
    series.append([statistics.mean(vals),statistics.median(vals),vals[int(.95*(len(vals)-1))]])
  for mode,off,v in zip(('off','aware'),(-.18,.18),series):
    ax.bar([i+off for i in range(3)],v,.35,label=mode.upper(),color=C[mode])
  ax.set_xticks(range(3),['Mean','Median','P95'])
  ax.set(ylabel='Seconds',title=f'DiLoCo H{h}: ready-to-complete')
  ax.legend();ax.grid(axis='y',alpha=.2)
  save(f'diloco_H{h}_ready_to_complete')
print('Figures generated ->',OUT)
