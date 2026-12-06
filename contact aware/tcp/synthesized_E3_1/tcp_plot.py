"""Explicit offline TCP comparison; never invoked automatically."""
import argparse,collections,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tcp_analyze import read,analyze
def main():
    p=argparse.ArgumentParser();p.add_argument('--off',type=Path,required=True);p.add_argument('--aware',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    runs=[a.off,a.aware];cfg=[json.loads((r/'e2_run_config.json').read_text()) for r in runs]
    for k in ('method','trace_sha256','max_epochs','eval_steps','dataset','seed','tcp_monitor','comm_timeout_s','nccl_topology_policy','nodes'):
        if cfg[0].get(k)!=cfg[1].get(k):p.error('Mismatched '+k)
    if [c['schedule_mode'] for c in cfg]!=['off','aware']:p.error('Require OFF then AWARE')
    a.out.mkdir(parents=True,exist_ok=True)
    sums=[analyze(r) for r in runs]
    data=[read(r/'tcp_analysis/tcp_intervals.csv') for r in runs];labels=['OFF','AWARE']
    def finish(fig,ax,name,x,y):
        ax.set(xlabel=x,ylabel=y);ax.grid(alpha=.25)
        if ax.get_legend_handles_labels()[0]:ax.legend()
        fig.tight_layout();fig.savefig(a.out/(name+'.png'),dpi=180);fig.savefig(a.out/(name+'.pdf'));plt.close(fig)
    for field in ('total_retrans','bytes_retrans','bytes_sent','bytes_acked'):
        fig,ax=plt.subplots()
        for label,seq in zip(labels,data):
            acc=0;x=[];y=[]
            for row in sorted(seq,key=lambda z:float(z['elapsed_s'])):
                if row[field]=='':continue
                acc+=int(row[field]);x.append(float(row['elapsed_s'])/60);y.append(acc)
            ax.plot(x,y,label=label)
        finish(fig,ax,'cumulative_'+field,'Training time (min)',field)
    for field in ('rto','backoff','cwnd'):
        fig,ax=plt.subplots()
        for label,seq in zip(labels,data):
            bins=collections.defaultdict(list)
            for row in seq:
                try:bins[int(float(row['elapsed_s']))].append(float(row[field]))
                except ValueError:pass
            if bins:ax.plot(sorted(bins),[max(bins[t]) for t in sorted(bins)],label=label)
        finish(fig,ax,field+'_max_per_second','Training time (s)','Maximum sampled '+field+' across sockets')
    for file,field,name in [('tcp_round_metrics.csv','duration_s','sync_duration_cdf'),('tcp_recovery_metrics.csv','recovery_upper_s','recovery_upper_cdf')]:
        fig,ax=plt.subplots()
        for label,r in zip(labels,runs):
            v=sorted(float(x[field]) for x in read(r/'tcp_analysis'/file) if x.get(field))
            if v:ax.step(v,[(i+1)/len(v) for i in range(len(v))],label=label)
        finish(fig,ax,name,'Seconds','Empirical CDF (observed only)')
    fig,ax=plt.subplots()
    for label,r in zip(labels,runs):
        seq=[x for x in read(r/'tcp_analysis/tcp_round_metrics.csv') if x.get('total_retrans')!='' and x.get('samples')!='0']
        ax.scatter([int(x['total_retrans']) for x in seq],[float(x['duration_s']) for x in seq],s=5,alpha=.4,label=label)
    finish(fig,ax,'retrans_vs_sync','Retransmitted segments (interior intervals)','Rank synchronization duration (s)')
    fig,ax=plt.subplots()
    for i,(label,s) in enumerate(zip(labels,sums)):
        tx=s['totals']['bytes_sent'];re=s['totals']['bytes_retrans']
        if tx is not None and re is not None and tx>=re:
            ax.bar(i,(tx-re)/1e9,label='Original payload' if i==0 else None)
            ax.bar(i,re/1e9,bottom=(tx-re)/1e9,label='Retransmitted payload' if i==0 else None)
    ax.set_xticks(range(2),labels)
    finish(fig,ax,'payload_volume','Policy','Observed TCP payload (GB)')
if __name__=='__main__':main()
