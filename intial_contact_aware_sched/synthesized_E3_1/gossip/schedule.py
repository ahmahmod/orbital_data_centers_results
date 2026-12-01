"""Native Gloo peer admission; no global barrier or adaptive H."""
import math
import os
import time
from collections import deque
from e3_schedule import ContactScheduler as _Base
from communication.contact_plan import LinkPlan

DEFAULTS=dict(E3_GLOO_POLICY='adaptive_v1',E3_GLOO_MARGIN_S='15',
    E3_GLOO_MIN_TRANSFER_S='.05',E3_GLOO_OPEN_GUARD_S='.25',
    E3_GLOO_OBSERVED_FACTOR='1.5',E3_GLOO_OBSERVED_WINDOW='32',
    E3_GLOO_OBSERVED_MAX_AGE_S='120',E3_GLOO_OBSERVED_QUANTILE='.9',
    E3_GLOO_QUEUE_POLICY='latest')

class ContactScheduler(_Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        cfg={k:os.getenv(k,v) for k,v in DEFAULTS.items()}
        self.policy=cfg['E3_GLOO_POLICY']
        self.queue_policy=cfg['E3_GLOO_QUEUE_POLICY']
        if self.policy not in ('adaptive_v1','legacy') or self.queue_policy not in ('latest','fifo'):
            raise ValueError('invalid Gloo policy')
        self.adaptive=self.mode=='aware' and self.policy=='adaptive_v1'
        self.latest=self.policy=='adaptive_v1' and self.queue_policy=='latest'
        self.age=float(cfg['E3_GLOO_OBSERVED_MAX_AGE_S'])
        self.quantile=float(cfg['E3_GLOO_OBSERVED_QUANTILE'])
        self.observed_factor=float(cfg['E3_GLOO_OBSERVED_FACTOR'])
        count=int(cfg['E3_GLOO_OBSERVED_WINDOW'])
        if count<1 or not all(math.isfinite(x) for x in (self.age,self.quantile,self.observed_factor)) or self.age<=0 or not 0<self.quantile<=1 or self.observed_factor<1:
            raise ValueError('invalid Gloo estimator parameters')
        self.samples=deque(maxlen=count)
        self.plans={}
        self.pending={}
        self.gloo_margin=float(cfg['E3_GLOO_MARGIN_S'])
        self.gloo_min=float(cfg['E3_GLOO_MIN_TRANSFER_S'])
        self.gloo_guard=float(cfg['E3_GLOO_OPEN_GUARD_S'])
        if not all(math.isfinite(x) and x>=0 for x in (self.gloo_margin,self.gloo_min,self.gloo_guard)):
            raise ValueError('invalid Gloo contact guards')

    def plan(self,peer):
        if peer not in self.plans:
            a,b=self.sats[self.rank],self.sats[peer]
            self.plans[peer]=LinkPlan(self.edges[a,b],self.edges[b,a],self.end-self.start,
                factor=self.factor,margin=self.gloo_margin,open_guard=self.gloo_guard,
                min_transfer=self.gloo_min)
        return self.plans[peer]

    def estimate_peer(self,peer,bytes_,window,at):
        trace=self.plan(peer).estimate(bytes_,window)
        rates=window[2:4];delay=sum(window[4:6])
        vals=sorted(s['elapsed'] for s in self.samples
            if s['peer']==peer and s['bytes']==bytes_
            and 0<=at-s['stamp']<=self.age
            and all(.8<=a/b<=1.25 for a,b in zip(s['rates'],rates))
            and abs(s['delay']-delay)<=max(.002,.25*delay))
        observed=vals[max(0,math.ceil(self.quantile*len(vals))-1)] if vals else 0.
        return max(trace,observed*self.observed_factor),trace,observed,len(vals)

    def next_slot(self,peer,bytes_,now):
        plan=self.plan(peer)
        for w in plan.windows:
            start=max(now,self.start+w[0]+plan.open_guard)
            end=min(self.end,self.start+w[1])
            estimate,trace,observed,n=self.estimate_peer(peer,bytes_,w,start)
            if start+estimate+plan.margin<=end:
                return start,end,w,estimate,trace,observed,n
        return None

    def gate(self,scope,step,bytes_,**kwargs):
        if scope!='peer':raise ValueError('Gossip scheduling must remain per-peer')
        if not self.adaptive:return super().gate(scope,step,bytes_,**kwargs)
        peer=kwargs['peer'];ready=time.time()
        opid=kwargs.get('comm_id') or f'{self.rank}-peer-{step}-{int(ready*1e6)}'
        fields=dict(comm_id=opid,current_step=step,sender_model_version=kwargs.get('version'),
            peer_rank=peer,logical_bytes=bytes_,scope=scope,comm_ready_unix=ready,
            message_created_unix=kwargs.get('created_unix',ready),
            current_H=int(self.method.removeprefix('gossip')),selected_H=int(self.method.removeprefix('gossip')),
            safety_margin_s=self.gloo_margin,rendezvous_mode='none')
        deferred=False
        while True:
            now=time.time()
            slot=self.next_slot(peer,bytes_,now)
            if slot is None or now>=self.end:
                self.record(**fields,scheduler_action='unavailable',decision_reason='no_feasible_bidirectional_contact',
                    communication_status='not_started',defer_duration_s=now-ready)
                return False,opid
            start,end,w,estimate,trace,observed,n=slot
            detail=dict(expected_contact_start_unix=self.start+w[0],expected_contact_end_unix=end,
                predicted_contact_end_unix=end,remaining_contact_s=end-now,
                estimated_sync_duration_s=estimate,
                note=f'gloo_adaptive;trace_s={trace:.6f};observed_s={observed:.6f};samples={n}')
            if start>now:
                if not deferred:
                    self.record(**fields,**detail,scheduler_action='defer',communication_status='deferred',
                        decision_reason='insufficient_bidirectional_contact',defer_duration_s=start-ready)
                    deferred=True
                time.sleep(min(.05,start-now))
                continue
            self.pending[opid]=(peer,bytes_,w,end,fields,detail,ready)
            return True,opid

    def begin_send(self,opid,version,created_unix):
        """Recheck admission after dequeuing a fresher same-size model."""
        if not self.adaptive:return True
        peer,bytes_,w,end,fields,detail,ready=self.pending.pop(opid)
        now=time.time()
        slot=self.next_slot(peer,bytes_,now)
        if slot is None or slot[0]>now:
            self.record(**fields,**detail,scheduler_action='unavailable',
                decision_reason='contact_changed_before_send',communication_status='not_started')
            return False
        start,end,w,estimate,trace,observed,n=slot
        fields.update(current_step=version,sender_model_version=version,message_created_unix=created_unix)
        detail.update(expected_contact_start_unix=self.start+w[0],expected_contact_end_unix=end,
            predicted_contact_end_unix=end,remaining_contact_s=end-now,estimated_sync_duration_s=estimate,
            note=f'gloo_adaptive;trace_s={trace:.6f};observed_s={observed:.6f};samples={n}')
        self.pending[opid]=(peer,bytes_,w,end,fields,detail,ready)
        self.record(**fields,**detail,scheduler_action='start',communication_status='started',
            decision_reason='predicted_bidirectional_window_feasible',comm_start_unix=now,
            defer_duration_s=max(0.,now-ready))
        return True

    def observe_send(self,opid,elapsed):
        entry=self.pending.pop(opid,None)
        if entry is None:return
        peer,bytes_,w,end,fields,detail,ready=entry
        now=time.time()
        # Do not train a regime estimator on transfers crossing its boundary.
        if now<=end and math.isfinite(elapsed) and elapsed>0:
            self.samples.append(dict(peer=peer,bytes=bytes_,rates=w[2:4],delay=sum(w[4:6]),
                stamp=now,elapsed=elapsed))
        self.record(comm_id=opid,current_step=fields['current_step'],peer_rank=peer,
            scheduler_action='gloo_observation',logical_bytes=bytes_,comm_blocked_s=elapsed,
            note=f'within_contact={int(now<=end)};observed_send_s={elapsed:.6f}')
