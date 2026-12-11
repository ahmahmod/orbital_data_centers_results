#!/usr/bin/env python3
"""Compare one E3_1 schedule-off run against an E3_1 schedule-aware run.
Distinct raw paths and matching method/trace/seed/model are enforced.
Outputs publication-ready descriptive figures, not significance claims.
"""
import argparse,csv,json,math
from pathlib import Path

def read(p):
    if not p.is_file():return []
    with p.open(newline='') as f:return list(csv.DictReader(f))
def obj(p):
    return json.loads(p.read_text())
def number(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def validation(p):
    config=obj(p/'e2_run_config.json')
    def within(v):
        if config.get('validation_schedule')=='every_step_checkpoint':
            v=[(t,a) for t,a in v if t<=float(config['duration_s'])]
        return sorted(v)
    if str(config.get('method','')).startswith('gossip') and config.get('validation_schedule')!='every_step_checkpoint':
        rank=read(p/'validation_rank0.csv')
        v=[(number(r.get('elapsed_s')),number(r.get('val_accuracy'))) for r in rank]
        v=[(t,a) for t,a in v if t is not None and a is not None]
        if v:return within(v)
    agg=read(p/'validation_aggregate.csv')
    if config.get('validation_schedule')=='every_step_checkpoint':
        from e3_analyze import invalid_anchor_steps
        bad=invalid_anchor_steps(p,config)
        return within([(float(r['elapsed_s']),float(r['mean_accuracy'])) for r in agg if r.get('complete')=='1'
                       and r.get('within_horizon')=='1' and r.get('step') not in bad])
    v=[(number(r.get('elapsed_s')),number(r.get('mean_accuracy'))) for r in agg]
    v=[(t,a) for t,a in v if t is not None and a is not None]
    if v:return within(v)
    rank=read(p/'validation_rank0.csv')
    v=[(number(r.get('elapsed_s')),number(r.get('val_accuracy'))) for r in rank]
    v=[(t,a) for t,a in v if t is not None and a is not None]
    return within(v)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--off',type=Path,required=True);ap.add_argument('--aware',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=None)
    a=ap.parse_args()
    if a.off.resolve()==a.aware.resolve():ap.error('different run folders required')
    configs=[obj(p/'e2_run_config.json') for p in (a.off,a.aware)]
    if configs[0].get('schedule_mode')!='off' or configs[1].get('schedule_mode')!='aware':
        ap.error('Expected --off scheduling-off and --aware scheduling-aware results')
    for key in ('method','trace_sha256','dataset','seed','model','duration_s','max_epochs','lr_schedule','lr_schedule_epochs','warmup_epochs','lr','min_lr','outer_lr','outer_momentum','training_profile','nccl_algorithm','control_transport','sync_transport','gloo_config','validation_schedule','eval_steps','comm_timeout_s','tc_applied','rate_scale','nccl_topology_policy'):
        if configs[0].get(key)!=configs[1].get(key):
            ap.error(f'Mismatched {key}: {configs[0].get(key)} vs {configs[1].get(key)}')
    results=[obj(p/'e3_summary.json') for p in (a.off,a.aware)]
    # Default comparisons live next to this technique's results directory.
    # E.g. gossip/results/<run> -> gossip/comparisons/<pair>.
    method=configs[0]['method']
    technique=('ddp' if method=='ddp' else
               'diloco' if method.startswith('diloco') else
               'gossip')
    root=Path(__file__).resolve().parent / technique
    default_name='comparison_'+method+'_'+a.aware.name
    out=a.out or (root/'comparisons'/default_name)
    out.mkdir(parents=True,exist_ok=True)
    keys=['run_success','operation_started_count','operation_completed_count','scheduled_outage_exposed_count','scheduled_outage_exposure_rate',
          'observed_failures','observed_timeout_events','total_explicit_deferral_s','total_rendezvous_wait_s',
          'transport_outage_exposed_count','transport_outage_exposure_rate',
          'completed_logical_bytes','successful_transmission_count','local_steps_during_union_outages',
          'total_logged_optimizer_steps','final_observed_accuracy','final_validation_elapsed_s',
          'message_staleness_s_median','message_staleness_s_p95']
    with (out/'comparison_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','off','aware','aware_minus_off','relative_change_pct'])
        for k in keys:
            x=results[0].get(k);y=results[1].get(k)
            xn=number(x);yn=number(y)
            delta=(yn-xn) if xn is not None and yn is not None else None
            pct=(100*delta/xn) if delta is not None and xn else None
            w.writerow([k,x,y,delta,pct])
        for threshold in ('50','60','70'):
            x=number(results[0].get('time_to_accuracy_s',{}).get(threshold))
            y=number(results[1].get('time_to_accuracy_s',{}).get(threshold))
            w.writerow(['time_to_accuracy_'+threshold,x,y,(y-x) if x is not None and y is not None else None,
                        100*(y-x)/x if x is not None and y is not None and x>0 else None])
    report=dict(method=configs[0]['method'],comparison_mode=configs[1].get('schedule_mode'),compared_runs=[str(a.off),str(a.aware)],
       matching_trace_sha=configs[0].get('trace_sha256'),
       warning='Descriptive comparison only. Check training status, measurement scope and run repetition.',
       off=results[0],aware=results[1])
    (out/'comparison_summary.json').write_text(json.dumps(report,indent=2))
    print('Wrote comparison CSV/JSON; plots disabled in this branch')

if __name__=='__main__':main()
