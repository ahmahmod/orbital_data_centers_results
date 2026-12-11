"""Amortized contact admission. K counts collectives, never local steps H.

All ranks execute the same granted count, without shared filesystem control
operations inside the grant. Time estimates are conservative, not guarantees.
A grant cannot be revoked unilaterally. Unexpected NCCL failures are fatal.
"""
import csv
from collections import deque
import math
import os
import time

from native_config import BATCH_DEFAULTS
from e3_control import ContactScheduler
from e3_schedule import ContactScheduler as BaseScheduler


class BatchScheduler(ContactScheduler):
    def __init__(self, *args, comm_timeout=900, sync_h=None, **kwargs):
        kwargs.setdefault('min_transfer',.5)
        super().__init__(*args, **kwargs)
        self.drain_timeout=max(self.timeout,float(comm_timeout)+60.)
        if self.mode != 'aware':
            raise ValueError('BatchScheduler is AWARE-only; use ReactiveScheduler for OFF')
        self.max_ops = int(os.getenv('E3_GRANT_MAX_OPS', BATCH_DEFAULTS['E3_GRANT_MAX_OPS']))
        self.local_step_budget = float(os.getenv('E3_LOCAL_STEP_BUDGET_S', '.25'))
        self.observed_factor = float(os.getenv('E3_OBSERVED_FACTOR', '1.5'))
        self.min_transfer = float(os.getenv('E3_MIN_TRANSFER_S', str(self.min_transfer)))
        if (self.max_ops < 1 or not math.isfinite(self.local_step_budget)
                or self.local_step_budget <= 0 or not math.isfinite(self.observed_factor)
                or self.observed_factor < 1 or not math.isfinite(self.min_transfer)
                or self.min_transfer < 0):
            raise ValueError('invalid batch scheduler parameters')
        # Global-collective spacing in local steps. Hierarchical DiLoCo uses
        # E3_HIER_GLOBAL_H here; the method H remains the intra-plane period.
        self.h = int(sync_h) if sync_h else int(''.join(c for c in self.method if c.isdigit()) or '1')
        if self.h < 1:raise ValueError('invalid global synchronization period')
        # Contact-driven H (E3_ADAPTIVE_H): only active when the trainer passes
        # local_budget_steps to gate(); otherwise the AWARE behavior is unchanged.
        self.min_defer_s = float(os.getenv('E3_ADAPTIVE_H_MIN_DEFER_S', '5'))
        if not math.isfinite(self.min_defer_s) or self.min_defer_s < 0:
            raise ValueError('invalid E3_ADAPTIVE_H_MIN_DEFER_S')
        self.last_local = None
        self.batch = None
        self.sample_count=int(os.getenv('E3_OBSERVED_WINDOW','32'))
        self.sample_age=float(os.getenv('E3_OBSERVED_MAX_AGE_S','120'))
        self.quantile=float(os.getenv('E3_OBSERVED_QUANTILE','.9'))
        if self.sample_count<1 or not math.isfinite(self.sample_age) or self.sample_age<=0 or not 0<self.quantile<=1:
            raise ValueError('invalid rolling estimator settings')
        self.samples=deque(maxlen=self.sample_count)
        self.compute_samples=deque(maxlen=self.sample_count)
        self.sync_samples=deque(maxlen=self.sample_count)
        self.estimator=os.getenv('E3_NCCL_ESTIMATOR','adaptive_v1')
        if self.estimator not in ('adaptive_v1','legacy'):
            raise ValueError('invalid NCCL estimator')
        self.compute_factor=float(os.getenv('E3_COMPUTE_FACTOR','1.5'))
        if not math.isfinite(self.compute_factor) or self.compute_factor<1:
            raise ValueError('invalid computation safety factor')
        self.required_edges=None
        self.topology='full_mesh'
        self.batch_file = (self.output / f'e3_batch_rank{self.rank}.csv').open('w', newline='', buffering=1)
        self.batch_writer = csv.DictWriter(self.batch_file, fieldnames=[
            'rank','method','mode','batch_id','first_step','last_step','K','H',
            'ready_unix','grant_unix','contact_end_unix','done_unix','all_done_unix',
            'grant_wait_s','contact_wait_s','control_wait_excluding_contact_s',
            'drain_wait_s','estimated_operation_s','observed_max_operation_s',
            'budget_overrun','status','rate_bps','recent_estimate_s','topology',
            'compute_estimate_s','sync_estimate_s','compute_calibrated','sync_calibrated',
            'operation_limit','uncalibrated_cap','contact_capacity','estimator',
            'defer_local_steps','next_contact_start_unix','local_budget_steps'])
        self.batch_writer.writeheader()

    @property
    def in_batch(self):
        return self.batch is not None

    def set_topology(self, topology):
        edges=topology['required_edges']
        if not edges or any(a==b or a not in range(4) or b not in range(4) for a,b in edges):
            raise ValueError('invalid NCCL topology edges')
        self.required_edges=[(self.sats[a],self.sats[b]) for a,b in edges]
        if any((b,a) not in self.required_edges for a,b in self.required_edges):
            raise ValueError('missing reverse TCP ACK path')
        reached={self.sats[0]}
        for _ in range(4):
            reached.update(b for a,b in self.required_edges if a in reached)
        if reached!=set(self.sats):raise ValueError('disconnected NCCL topology')
        self.topology=topology['effective']
        self.window_cache.clear()

    def required(self, scope, peer=None):
        if scope=='collective' and getattr(self,'required_edges',None) is not None:
            return self.required_edges
        return super().required(scope,peer)

    def _recent(self, rows, at, rate, delay, full):
        """Worst rank's rolling nearest-rank quantile, only comparable
        contact regimes; samples expire even while waiting for a grant."""
        per_rank=[]
        for row in rows:
            values=sorted(s['elapsed'] for s in row['samples']
                          if -1<=at-s['stamp']<self.sample_age
                          and .8<=s['rate']/rate<=1.25
                          and abs(s['delay']-delay)<=max(.002,.25*delay)
                          and s['full']==full)
            if values:
                per_rank.append(values[max(0,math.ceil(self.quantile*len(values))-1)])
        return max(per_rank,default=0.),len(per_rank)==4

    def observe_compute(self, elapsed):
        """DiLoCo local block or DDP work outside backward; no admission/validation."""
        if math.isfinite(elapsed) and elapsed>0:
            self.compute_samples.append(float(elapsed))

    def observe_sync(self, elapsed):
        """DiLoCo collective/outer update or DDP backward with NCCL; no admission."""
        if self.batch is None or not math.isfinite(elapsed) or elapsed<=0:return
        result=self.batch['result']
        self.sync_samples.append(dict(stamp=time.time(),rate=result['rate'],
            delay=result['delay'],elapsed=float(elapsed),full=False))

    def _compute(self,rows):
        per_rank=[]
        for row in rows:
            values=sorted(v for v in row.get('compute_samples',[]) if math.isfinite(v) and v>0)
            if values:per_rank.append(values[max(0,math.ceil(self.quantile*len(values))-1)])
        # Computation is independent of the link regime. Retain the rolling
        # sample window across outages, but use the startup floor if incomplete.
        calibrated=len(per_rank)==4
        value=max(per_rank,default=0.)*self.compute_factor
        return (value if calibrated else max(value,self.h*self.local_step_budget)),calibrated

    def _plan(self, now, bytes_, limit, rows):
        if limit<1 or now>=self.end:return None
        # Reconsider a contact when an old outlier expires, rather than
        # waiting an additional orbital window solely due to stale data.
        expiries=sorted({s['stamp']+self.sample_age for row in rows
                         for s in row['samples']+row.get('sync_samples',[])
                         if s['stamp']+self.sample_age>now})
        for window in self.windows(self.required('collective')):
            earliest=max(now,self.start+window[0]+self.open_guard)
            end=min(self.end,self.start+window[1])
            if earliest>=end:continue
            rate,delay=window[2],window[4]
            for start in [earliest]+[x for x in expiries if earliest<x<end]:
                observed,calibrated=self._recent(rows,start,rate,delay,True)
                first_observed,_=self._recent(rows,start,rate,delay,False)
                cap=min(self.max_ops,limit)
                transfer=self.estimate(bytes_,window,'collective')
                compute=self.h*self.local_step_budget
                sync=transfer
                compute_ok=False
                sync_ok=calibrated
                if self.estimator=='adaptive_v1':
                    compute,compute_ok=self._compute(rows)
                    sync_obs,sync_ok=self._recent(
                        [dict(samples=r.get('sync_samples',[])) for r in rows],
                        start,rate,delay,False)
                    sync=max(transfer,sync_obs*self.observed_factor)
                    # Full-round observations remain an extra safety bound.
                    unit=max(compute+sync,observed*self.observed_factor)
                    # DDP gates before forward: the first grant operation is a
                    # complete step, unlike DiLoCo's already-computed first delta.
                    first=unit if self.h==1 else max(sync,first_observed*self.observed_factor)
                    calibrated=compute_ok and sync_ok
                else:
                    unit=max(transfer+compute,observed*self.observed_factor)
                    first=unit if self.h==1 else max(transfer+self.local_step_budget,
                                                      first_observed*self.observed_factor)
                if not calibrated:cap=min(cap,1 if self.h==1 else 2)
                budget=end-start-self.margin-self.launch_guard
                if budget<first:continue
                capacity=1+max(0,int((budget-first)/unit))
                k=min(cap,capacity)
                return dict(start=start,end=end,estimate=unit,first_estimate=first,
                            K=k,rate=rate,delay=delay,recent_estimate=observed,
                            compute_estimate_s=compute,sync_estimate_s=sync,
                            compute_calibrated=compute_ok,sync_calibrated=sync_ok,
                            operation_limit=limit,uncalibrated_cap=cap,
                            contact_capacity=capacity,estimator=self.estimator)
        return None

    def _state(self, folder, state, **details):
        if self.rank!=0:return
        values=' '.join(f'{k}={v}' for k,v in details.items())
        print(f'[E3] {folder.name} {state} {values}',flush=True)

    def _local_steps(self, plan, now, rows, budget):
        """Whole global-sync blocks that fit before the predicted contact.

        Uses the same conservative per-block compute estimate as admission, so
        ranks tend to arrive slightly early and simply re-check (cheap), rather
        than late (wasted contact). Returns 0 when idling is the better choice.
        """
        if budget is None:return 0
        wait=plan['start']-now
        if wait<max(self.min_defer_s,1e-9):return 0
        block,_=self._compute(rows)
        block=max(block,1e-3)
        blocks=min(int(wait//block),int(budget)//self.h)
        return max(0,blocks)*self.h

    def _coordinate_batch(self, folder, bytes_, limit, budget=None):
        self._state(folder,'WAIT_READY')
        rows = self._all(folder, 'ready', time.monotonic() + self.timeout)
        if any(row['bytes'] != bytes_ or row['limit'] != limit for row in rows):
            raise RuntimeError('Inconsistent collective payload or remaining operation count')
        if any(row.get('local_budget') != budget for row in rows):
            raise RuntimeError('Inconsistent adaptive-H local budget across ranks')
        last_state=None
        last_report=0.
        contact_wait = 0.
        attempt = 0
        while True:
            self._check_failure()
            now = time.time()
            plan = self._plan(now, bytes_, limit, rows)
            if plan is None:
                self._state(folder,'STOP',reason='no_feasible_contact_or_wall_budget')
                return dict(action='stop', reason='no_feasible_contact_or_wall_budget',
                            contact_wait=contact_wait)
            if plan['start'] > now:
                steps=self._local_steps(plan,now,rows,budget) if contact_wait==0 else 0
                if steps:
                    self._state(folder,'LOCAL',elapsed=round(now-self.start,2),
                                next_start=round(plan['start']-self.start,2),steps=steps)
                    return dict(action='local', reason='adaptive_h_train_through_outage',
                                steps=steps, next_start=plan['start'], contact_wait=0.)
                if last_state!='WAIT_CONTACT' or now-last_report>=30:
                    self._state(folder,'WAIT_CONTACT',elapsed=round(now-self.start,2),
                                next_start=round(plan['start']-self.start,2),
                                wait_s=round(plan['start']-now,2),estimate=round(plan['estimate'],3))
                    last_state='WAIT_CONTACT';last_report=now
                before = time.monotonic()
                time.sleep(min(.1, plan['start'] - now))
                contact_wait += time.monotonic() - before
                continue
            if not self._replay_ready(now - self.start):
                if last_state!='WAIT_REPLAY' or now-last_report>=30:
                    self._state(folder,'WAIT_REPLAY',elapsed=round(now-self.start,2))
                    last_state='WAIT_REPLAY';last_report=now
                before = time.monotonic()
                time.sleep(self.poll)
                contact_wait += time.monotonic() - before
                continue
            self._state(folder,'PREPARE',K=plan['K'],estimate=round(plan['estimate'],3),
                         compute=round(plan['compute_estimate_s'],3),sync=round(plan['sync_estimate_s'],3),
                         compute_ok=plan['compute_calibrated'],sync_ok=plan['sync_calibrated'],
                         limit=plan['operation_limit'],cap=plan['uncalibrated_cap'],capacity=plan['contact_capacity'])
            self._write(folder / f'prepare_{attempt}.json', **plan)
            self._write(folder / f'ack_{attempt}_0.json', ack=True)
            self._all(folder, f'ack_{attempt}', time.monotonic() + self.timeout)
            now = time.time()
            fresh = self._plan(now, bytes_, limit, rows)
            if fresh is None:
                return dict(action='stop', reason='no_feasible_contact_or_wall_budget',
                            contact_wait=contact_wait)
            if (fresh['start'] > now or fresh['end'] != plan['end']
                    or (self.mode == 'aware' and not self._replay_ready(now - self.start))):
                self._write(folder / f'retry_{attempt}.json', retry=True)
                attempt += 1
                continue
            # ACKs acknowledge readiness, not a fixed K. Only the final grant
            # authorizes operations; it may shrink if time was spent in ACKs.
            fresh['K'] = min(fresh['K'], plan['K'])
            self._state(folder,'GRANT',K=fresh['K'],estimate=round(fresh['estimate'],3),rate_mbps=round(fresh['rate']/1e6,1),contact_end=round(fresh['end']-self.start,2))
            return dict(action='grant', reason='predicted_window_feasible'
                        if self.mode == 'aware' else 'baseline_no_schedule',
                        contact_wait=contact_wait, **fresh)

    def _follow_batch(self, folder):
        attempt = 0
        deadline = time.monotonic() + max(0., self.end - time.time()) + self.timeout
        while True:
            self._check_failure()
            result = self._read(folder / 'decision.json')
            if result is not None:
                return result
            proposal = self._read(folder / f'prepare_{attempt}.json')
            if proposal is not None:
                self._write(folder / f'ack_{attempt}_{self.rank}.json', ack=True)
                result = self._wait(lambda: self._read(folder / 'decision.json')
                                    or self._read(folder / f'retry_{attempt}.json'),
                                    deadline, 'batch decision')
                if not result.get('retry'):
                    return result
                attempt += 1
            elif time.monotonic() >= deadline:
                raise TimeoutError(f'No batch decision: {folder}')
            else:
                time.sleep(self.poll)

    def gate(self, scope, step, bytes_, *, remaining_ops=1, tag='main', local_budget_steps=None):
        """Return (True|False, opid); with local_budget_steps also ('local', opid).

        'local' means every rank agreed to run ``self.last_local['steps']``
        more local steps before the next global-sync attempt (adaptive H).
        """
        if scope != 'collective':
            raise ValueError('BatchScheduler only supports collectives')
        opid = f'{self.rank}-{tag}-{step}'
        ready = time.time()
        wait = contact_wait = 0.
        budget=None if local_budget_steps is None else max(0,int(local_budget_steps))
        if self.batch is None:
            folder = self.control / f'batch_{tag}_{step:09d}'
            self._write(folder / f'ready_{self.rank}.json', bytes=int(bytes_),
                        limit=int(remaining_ops), samples=list(self.samples),
                        compute_samples=list(self.compute_samples),sync_samples=list(self.sync_samples),
                        local_budget=budget)
            if self.rank == 0:
                result = self._coordinate_batch(folder, bytes_, int(remaining_ops), budget)
                self._write(folder / 'decision.json', **result)
            else:
                result = self._follow_batch(folder)
            now = time.time()
            wait = now - ready
            contact_wait = min(wait, result['contact_wait'])
            if result['action'] == 'local':
                if budget is None:
                    raise RuntimeError('Local-training decision without adaptive-H opt-in')
                steps=int(result['steps'])
                if steps<self.h or steps%self.h or steps>budget:
                    raise RuntimeError('Invalid adaptive-H local step decision')
                self.last_local=dict(steps=steps,next_start=result['next_start'],decided=now,
                                     control_wait=wait,step=step)
                self.record(comm_id=opid, current_step=step, scope=scope, logical_bytes=bytes_,
                            scheduler_action='defer_local', communication_status='deferred_local',
                            decision_reason=result['reason'], comm_ready_unix=ready,
                            current_H=self.h, selected_H=steps,
                            next_contact_start_unix=result['next_start'],
                            expected_contact_start_unix=result['next_start'],
                            rendezvous_wait_s=wait, defer_duration_s=0.,
                            note=f'gate_tag={tag};local_steps={steps};budget={budget}')
                self.batch_writer.writerow(dict(rank=self.rank,method=self.method,mode=self.mode,
                    batch_id=folder.name,first_step=step,K=0,H=self.h,ready_unix=ready,
                    grant_wait_s=wait,contact_wait_s=0.,control_wait_excluding_contact_s=wait,
                    status='defer_local',defer_local_steps=steps,
                    next_contact_start_unix=result['next_start'],local_budget_steps=budget))
                return 'local', opid
            if result['action'] == 'stop':
                self.record(comm_id=opid, current_step=step, scope=scope,
                            logical_bytes=bytes_, scheduler_action='unavailable',
                            communication_status='not_started', decision_reason=result['reason'],
                            comm_ready_unix=ready, defer_duration_s=contact_wait,
                            rendezvous_wait_s=max(0.,wait-contact_wait), note='gate_tag='+tag)
                self.batch_writer.writerow(dict(rank=self.rank,method=self.method,mode=self.mode,
                    batch_id=folder.name,first_step=step,K=0,H=self.h,ready_unix=ready,
                    grant_wait_s=wait,contact_wait_s=contact_wait,
                    control_wait_excluding_contact_s=max(0.,wait-contact_wait),status='stop',
                    local_budget_steps=budget))
                return False, opid
            k = int(result['K'])
            if not 1 <= k <= remaining_ops:
                raise RuntimeError('Invalid granted count')
            self.batch = dict(folder=folder, first=step, next=step, bytes=bytes_,
                              tag=tag, K=k, remaining=k, result=result, ready=ready,
                              wait=wait, contact_wait=contact_wait, granted=now, budget=budget,
                              last_tick=time.monotonic(), peak=0.)
        b = self.batch
        if b['next'] != step or b['bytes'] != bytes_ or b['tag'] != tag or self.active:
            raise RuntimeError('Collective order mismatch inside batch')
        self.active[opid] = b['folder']
        fields = dict(comm_id=opid,current_step=step,scope=scope,logical_bytes=bytes_,
                      current_H=self.h,selected_H=self.h,comm_ready_unix=ready,
                      decision_reason=b['result']['reason'],note='gate_tag='+tag,
                      rendezvous_mode='batch_boundary' if step==b['first'] else 'batch_fast_path',
                      rendezvous_wait_s=max(0.,wait-contact_wait),defer_duration_s=contact_wait)
        if self.mode == 'aware':
            fields.update(expected_contact_start_unix=b['result']['start'],
                          expected_contact_end_unix=b['result']['end'],
                          predicted_contact_end_unix=b['result']['end'],
                          remaining_contact_s=b['result']['end']-time.time(),
                          estimated_sync_duration_s=b['result']['estimate'],
                          safety_margin_s=self.margin)
        if contact_wait > self.poll:
            self.record(**fields,scheduler_action='defer',communication_status='deferred')
        self.record(**fields,scheduler_action='start',comm_start_unix=time.time(),
                    communication_status='started')
        return True, opid

    def complete(self, comm_id, step, bytes_=0, **kwargs):
        """Local communication completion; no filesystem rendezvous here."""
        if comm_id not in self.active:
            raise RuntimeError('No active collective')
        # Skip the parent per-operation DONE barrier.
        BaseScheduler.complete(self, comm_id, step, bytes_, **kwargs)

    def finish_operation(self, comm_id, step):
        """After the optimizer/outer update and CUDA completion, drain at K."""
        b = self.batch
        if b is None or b['next'] != step or comm_id not in self.active:
            raise RuntimeError('Unexpected batch completion')
        self.active.pop(comm_id)
        tick = time.monotonic()
        elapsed = tick - b['last_tick']
        b['last_tick'] = tick
        # The first DiLoCo interval starts after local computation. It can
        # inform a floor but not calibrate full-round timing.
        self.samples.append(dict(stamp=time.time(),rate=b['result']['rate'],
                                 delay=b['result']['delay'],elapsed=elapsed,
                                 full=self.h==1 or step!=b['first']))
        b['peak'] = max(b['peak'], elapsed)
        b['remaining'] -= 1
        b['next'] += self.h
        if b['remaining']:
            return
        done = time.time()
        self._state(b['folder'],'DRAIN',K=b['K'])
        self._write(b['folder'] / f'done_{self.rank}.json', done=done)
        rows = self._all(b['folder'], 'done', time.monotonic() + self.drain_timeout)
        after = time.time()
        overrun = self.mode == 'aware' and max(row['done'] for row in rows) > b['result']['end']
        self.batch_writer.writerow(dict(rank=self.rank,method=self.method,mode=self.mode,
            batch_id=b['folder'].name,first_step=b['first'],last_step=step,K=b['K'],H=self.h,local_budget_steps=b.get('budget'),
            ready_unix=b['ready'],grant_unix=b['granted'],contact_end_unix=b['result']['end'],
            done_unix=done,all_done_unix=after,grant_wait_s=b['wait'],
            contact_wait_s=b['contact_wait'],control_wait_excluding_contact_s=max(0.,b['wait']-b['contact_wait']),
            drain_wait_s=after-done,estimated_operation_s=b['result']['estimate'],
            observed_max_operation_s=b['peak'],budget_overrun=int(overrun),status='drained',rate_bps=b['result']['rate'],
            recent_estimate_s=b['result']['recent_estimate'],topology=self.topology,
            **{key:b['result'][key] for key in ('compute_estimate_s','sync_estimate_s',
                'compute_calibrated','sync_calibrated','operation_limit','uncalibrated_cap',
                'contact_capacity','estimator')}))
        self._state(b['folder'],'DONE',drain_s=round(after-done,3),overrun=int(overrun))
        self.record(comm_id=comm_id,current_step=step,scheduler_action='global_commit',
                    communication_status='committed',note='batch_drained')
        self.batch = None

    def close(self):
        self.batch_file.close()
        super().close()
