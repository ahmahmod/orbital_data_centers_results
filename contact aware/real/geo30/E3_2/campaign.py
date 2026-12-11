#!/usr/bin/env python3
"""One resumable, native-only campaign driver for DDP, DiLoCo and Gossip."""
import argparse
import csv
import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from native_config import (FAMILIES, NCCL_PROFILE, GLOO_PROFILE, DDP_ADAPTIVE_TIMING, BATCH_DEFAULTS,
                           REACTIVE_DEFAULTS, GLOO_DEFAULTS, env_options, validate_options, training_options, learning_metadata)

from tcp_monitor import config as tcp_config
from plan_config import satellites, trace_path, selected_set, selected_hours, validate_satellites
import adaptive_config

ROOT = Path(__file__).resolve().parent


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(b, dict):
        return isinstance(a, dict) and all(k in a and same(a[k], v) for k,v in b.items())
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return a == b


def checked_list(raw, valid, name):
    result=raw.split()
    if not result or len(set(result))!=len(result) or any(v not in valid for v in result):
        raise ValueError(f'{name} must select distinct values from {valid}')
    return result


def check_trace(path, duration, worker_ids):
    intervals={}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key=(row['src'],row['dst'])
            a,b=float(row['t_start_s']),float(row['t_end_s'])
            if not math.isfinite(a) or not math.isfinite(b) or b<=a:
                raise ValueError(f'Invalid trace interval {key}: {a},{b}')
            intervals.setdefault(key,[]).append((a,b))
    sats=worker_ids
    expected={(a,b) for a in sats for b in sats if a!=b}
    if set(intervals)!=expected:
        raise ValueError('Trace must contain exactly the 12 directed worker edges')
    for key,segments in intervals.items():
        segments.sort()
        if segments[0][0]>1e-6 or segments[-1][1]<duration-1e-6 or any(
                abs(a[1]-b[0])>1e-5 for a,b in zip(segments,segments[1:])):
            raise ValueError(f'Incomplete/discontinuous trace for {key}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configuration(family, source=None, root=ROOT):
    env=dict(os.environ if source is None else source)
    defaults=dict(MAX_SECONDS='10800', DATASET='cifar100', TC_APPLY='1',
        E2_CONFIRM_SHAPING='1', E2_CONFIRM_SHARED_TC='0', E2_REMOTE_MODE='deploy',
        AUTO_DRY_RUN='0', AUTO_RETRY_FAILED='0', AUTO_REPETITION='R01', AUTO_START_BUFFER_S='2400',
        AUTO_METHODS=' '.join(FAMILIES[family]), AUTO_MODES='off aware', AUTO_RATE_SCALE='1',
        E2_COMM_TIMEOUT='1800', E2_SHUTDOWN_GRACE='300', E2_EVAL_INTERVAL_S='300',
        E2_RESOURCE_INTERVAL_S='2', E2_LOG_EVERY='20', E2_OUTER_LR='0.3', E2_OUTER_MOMENTUM='0.9',
        E3_EVAL_STEPS='0' if family=='gossip' else '1024' if family=='diloco' else '128', E3_MARGIN_S='15', E3_ESTIMATE_FACTOR='2',
        E3_NCCL_TOPOLOGY='ring_strict', STARTUP_LEAD='150', E3_STARTUP_READY_TIMEOUT='1800')
    defaults.update(BATCH_DEFAULTS, **REACTIVE_DEFAULTS, **GLOO_DEFAULTS)
    # Optional adaptive contact-aware control (DiLoCo only); all off by default.
    defaults.update(adaptive_config.DEFAULTS)
    # Keep NCCL/Gloo sockets alive through long ring outages (restored after each run).
    defaults['E3_TCP_RETRIES2']='auto'
    # Replicate the verified E3_1 R03 DiLoCo profile (K32/V128) except
    # K<=1024 (default max grant) and a 2700s timeout to cover the longest geo13 ring gap (2481.541s).
    # Preserve external overrides and leave DDP/Gossip defaults unchanged.
    if family=='diloco':
        defaults.update(E3_GRANT_MAX_OPS='1024', E3_EVAL_STEPS='128',
                        E2_COMM_TIMEOUT='2700')
    if 'MAX_SECONDS' not in env:
        defaults['MAX_SECONDS']=str(selected_hours(env.get('TRACE_HOURS','6'))*3600)
    explicit_timeout='E2_COMM_TIMEOUT' in env
    env={**defaults,**env}
    env['TRACE_SET']=selected_set(env.get('TRACE_SET','geo30'))
    env['TRACE_HOURS']=str(selected_hours(env.get('TRACE_HOURS','6')))
    env.update(training_options(env))
    tcp_config(env,enabled=family!='gossip')
    for key in ('AUTO_DRY_RUN','AUTO_RETRY_FAILED','TC_APPLY','E2_CONFIRM_SHAPING','E2_CONFIRM_SHARED_TC'):
        if env[key] not in ('0','1'):raise ValueError(f'{key} must be 0 or 1')
    if env['DATASET'] not in ('synthetic','cifar100'):raise ValueError('Invalid DATASET')
    duration=int(env['MAX_SECONDS'])
    if not 60<=duration<=36000:raise ValueError('MAX_SECONDS must be 60..36000')
    if int(env['AUTO_START_BUFFER_S'])<0 or int(env['E2_SHUTDOWN_GRACE'])<60 or int(env['E2_COMM_TIMEOUT'])<=0:
        raise ValueError('Invalid startup/cleanup/communication budget')
    if not re.fullmatch(r'R[0-9]+',env['AUTO_REPETITION']):raise ValueError('AUTO_REPETITION must be R01, R02, ...')
    methods=checked_list(env['AUTO_METHODS'],FAMILIES[family],'AUTO_METHODS')
    modes=checked_list(env['AUTO_MODES'],('off','aware'),'AUTO_MODES')
    backend='gloo' if family=='gossip' else 'nccl'
    if env.get('AUTO_TRANSPORTS',backend).split()!=[backend]:
        raise ValueError(f'This branch only supports {backend} for {family}')
    for key,value in (('E3_SYNC_TRANSPORT','nccl'),('E3_GOSSIP_TRANSPORT','gloo')):
        if env.get(key,value)!=value:raise ValueError(f'{key} must be {value} in the native-only branch')
        env[key]=value
    if family=='gossip' and int(env['E3_EVAL_STEPS'])<0:
        raise ValueError('Gossip E3_EVAL_STEPS must be zero (epoch) or positive')
    if family!='gossip' and any(int(env['E3_EVAL_STEPS'])<1 or int(env['E3_EVAL_STEPS'])%int(''.join(filter(str.isdigit,m)) or '1') for m in methods):
        raise ValueError('E3_EVAL_STEPS must be a positive multiple of H')
    if env['E3_NCCL_TOPOLOGY'] not in ('ring_strict','ring_auto','full_mesh'):raise ValueError('Invalid NCCL topology policy')
    validate_options(env)
    for key,minimum,strict in (('AUTO_RATE_SCALE',0,True),('E3_MARGIN_S',0,False),('E3_ESTIMATE_FACTOR',1,False),
                               ('E2_EVAL_INTERVAL_S',0,False),('E2_RESOURCE_INTERVAL_S',0,True),
                               ('E2_OUTER_LR',0,True),('E2_OUTER_MOMENTUM',0,False)):
        v=float(env[key])
        if not math.isfinite(v) or v<minimum or (strict and v==minimum):raise ValueError(f'Invalid {key}')
    trace=Path(env.get('AUTO_TRACE',str(trace_path(env['TRACE_SET'],env['TRACE_HOURS'])))).resolve()
    validate_satellites(trace,satellites(env['TRACE_SET']))
    sha=check_trace(trace,duration,satellites(env['TRACE_SET']))
    sats=satellites(env['TRACE_SET'])
    if not explicit_timeout:
        # Every family needs a timeout that outlasts the longest ring outage
        # (geo30: 2006 s > the old 1800 s DDP/Gossip default).
        env['E2_COMM_TIMEOUT']=str(adaptive_config.recommended_comm_timeout(
            trace,sats,duration,int(env['E2_COMM_TIMEOUT'])))
    adaptive_config.resolve_tcp_retries2(env['E3_TCP_RETRIES2'],int(env['E2_COMM_TIMEOUT']))
    flags=[k for k in ('E3_ADAPTIVE_H','E3_HIERARCHICAL','E3_HIERARCHICAL_IN_OFF') if env.get(k)=='1']
    if flags and family!='diloco':
        raise ValueError(f'{", ".join(flags)} apply to DiLoCo only; unset them for {family}')
    for m in methods:
        for mode in modes:
            # Validates flags, plane groups and periods before any reservation work.
            adaptive_config.resolve(env,m,mode,trace,sats,duration,int(env['E3_EVAL_STEPS']))
    if env.get('E3_ADAPTIVE_H')=='1' and 'aware' not in modes:
        raise ValueError('E3_ADAPTIVE_H=1 only changes AWARE runs; include aware in AUTO_MODES')
    return env,methods,modes,trace,sha


def extension_config(method, mode, env, trace=None):
    trace=trace or Path(env.get('AUTO_TRACE',str(trace_path(env['TRACE_SET'],env['TRACE_HOURS'])))).resolve()
    return adaptive_config.resolve(env,method,mode,trace,satellites(env['TRACE_SET']),
                                   int(env['MAX_SECONDS']),int(env['E3_EVAL_STEPS']))


def expected_config(method, mode, env, trace_sha):
    gossip=method.startswith('gossip')
    out=dict(method=method,schedule_mode=mode,training_profile=GLOO_PROFILE if gossip else NCCL_PROFILE,
        duration_s=int(env['MAX_SECONDS']),dataset=env['DATASET'],trace_sha256=trace_sha,
        tc_applied=env['TC_APPLY']=='1',rate_scale=float(env['AUTO_RATE_SCALE']),seed=2026,
        model='ResNet18_CIFAR_stem',batch_size=32,num_workers=4,
        comm_timeout_s=int(env['E2_COMM_TIMEOUT']),shutdown_grace_s=int(env['E2_SHUTDOWN_GRACE']),
        eval_interval_s=float(env['E2_EVAL_INTERVAL_S']),resource_interval_s=float(env['E2_RESOURCE_INTERVAL_S']),
        eval_steps=int(env['E3_EVAL_STEPS']) or None,
        validation_schedule='every_epoch' if gossip and int(env['E3_EVAL_STEPS'])==0 else 'every_step_checkpoint',
        outer_lr=float(env['E2_OUTER_LR']),outer_momentum=float(env['E2_OUTER_MOMENTUM']),
        e3_margin_s=float(env['E3_MARGIN_S']),e3_estimate_factor=float(env['E3_ESTIMATE_FACTOR']),
        sync_transport='native_gloo' if gossip else 'native_nccl')
    out.update(learning_metadata(int(env['MAX_EPOCHS']),int(env['LR_SCHEDULE_EPOCHS']),
        int(env['WARMUP_EPOCHS']),float(env['LEARNING_RATE']),float(env['MIN_LEARNING_RATE'])))
    out['tcp_monitor']=tcp_config(env,enabled=not gossip)
    if gossip:
        out['gloo_config']=env_options(GLOO_DEFAULTS,env)
    else:
        out.update(nccl_algorithm='Ring',nccl_topology_policy=env['E3_NCCL_TOPOLOGY'])
        if mode=='aware':
            out['nccl_grant_config']=env_options(BATCH_DEFAULTS,env)
            if method=='ddp' and env['E3_NCCL_ESTIMATOR']=='adaptive_v1':
                out['ddp_adaptive_timing']=DDP_ADAPTIVE_TIMING
        else:out['reactive_stop_config']=env_options(REACTIVE_DEFAULTS,env)
    ext=extension_config(method,mode,env)
    if ext:out['adaptive_control']=ext
    retries=adaptive_config.resolve_tcp_retries2(env['E3_TCP_RETRIES2'],int(env['E2_COMM_TIMEOUT']))
    if retries is not None:out['tcp_retries2_policy']=dict(value=retries)
    return out


def case_label(method, mode, env, wanted):
    if method.startswith('gossip'):
        label=f"gloo_{env['E3_GLOO_POLICY']}_{env['E3_GLOO_QUEUE_POLICY']}_M{env['E3_GLOO_MARGIN_S']}"
    else:
        label=f"nccl_K{env['E3_GRANT_MAX_OPS']}_V{env['E3_EVAL_STEPS']}_{env['E3_NCCL_ESTIMATOR']}"
    label+=adaptive_config.label(wanted.get('adaptive_control'))
    label+=f"_E{env['MAX_EPOCHS']}_LR{env['LR_SCHEDULE_EPOCHS']}_W{env['WARMUP_EPOCHS']}"
    if method.startswith('gossip'):label+=f"_V{env['E3_EVAL_STEPS']}"
    fingerprint=hashlib.sha256(json.dumps(wanted,sort_keys=True).encode()).hexdigest()[:10]
    return f"{label}_{fingerprint}_{env['MAX_SECONDS']}s_{env['AUTO_REPETITION']}"


def existing(root, method, mode, env, wanted):
    label=case_label(method,mode,env,wanted)
    for d in sorted(root.glob(f'E3_2_{method}_{mode}_*'),reverse=True):
        if not d.is_dir():continue
        match=re.search(r'(?:^|_)R([0-9]+)(?:_|$)',d.name)
        if not match or 'R'+match[1]!=env['AUTO_REPETITION']:continue
        c=load(d/'e2_run_config.json')
        if c:
            # Older archives recorded the schedule label but not its component fields.
            if c.get('lr_schedule')=='warmup5_cosine100' and c.get('max_epochs')==100:
                for key,value in dict(lr_schedule_epochs=100,warmup_epochs=5,min_lr=.0001).items():
                    c.setdefault(key,value)
            if not same(c,wanted):continue
            # same() only checks wanted's keys: never let an adaptive/hierarchical
            # run satisfy the plain AWARE case, or vice versa.
            if bool(c.get('adaptive_control'))!=bool(wanted.get('adaptive_control')):continue
            if bool(c.get('tcp_retries2_policy'))!=bool(wanted.get('tcp_retries2_policy')):continue
        if not c and f'_{label}_' not in d.name:continue
        status,summary=load(d/'execution_status.json'),load(d/'e3_summary.json')
        success=status.get('success') is True and summary.get('run_success') is True and status.get('measurement_success',True) is True
        if success or env['AUTO_RETRY_FAILED']=='0':
            return str(d)+(' (success)' if success else ' (failed/incomplete; preserved)')
    return None


def remaining(env):
    if env.get('AUTO_JOB_END_UNIX'):
        return int(float(env['AUTO_JOB_END_UNIX'])-time.time())
    job=env['OAR_JOB_ID']
    raw=json.loads(subprocess.check_output(['oarstat','-fj',job,'-J'],text=True,timeout=20))
    obj=raw.get(job,raw) if isinstance(raw,dict) else raw[0]
    if obj.get('state')!='Running':raise RuntimeError('OAR job is not running')
    start=obj.get('start_time') or obj.get('startTime')
    wall=obj.get('walltime') or obj.get('wall_time')
    if isinstance(wall,str) and ':' in wall:
        h,m,s=map(int,wall.split(':'));wall=h*3600+m*60+s
    return int(float(start)+float(wall)-time.time())


def safe_nodes(env):
    from remote import read_state, ssh
    from deployment import guard_idle
    state=read_state()
    if env['TC_APPLY']=='1' and state.get('network_mode')=='selective_tc' and env['E2_CONFIRM_SHARED_TC']!='1':
        raise RuntimeError('Shared NIC: verify recovery and set E2_CONFIRM_SHARED_TC=1')
    nodes=[n['host'] for n in state['nodes']]
    # Migrates pre-existing reservations without trusting changed key pins.
    for node in nodes:
        ssh(node,'hostname',timeout=25,enroll=True)
    guard_idle(nodes)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family',choices=tuple(FAMILIES))
    parser.add_argument('--dry-run',action='store_true')
    args=parser.parse_args(argv)
    try:
        env,methods,modes,trace,sha=configuration(args.family)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
    dry=args.dry_run or env['AUTO_DRY_RUN']=='1'
    cases=[(m,s,expected_config(m,s,env,sha)) for m in methods for s in modes]
    results=ROOT/args.family/'results'
    def plan():
        print(f"{args.family}: {len(cases)} cases; up to {len(cases)*int(env['MAX_SECONDS'])} training seconds; setup/cleanup extra")
        print(f"trace={trace}; sha256={sha}; TC_APPLY={env['TC_APPLY']}; repetition={env['AUTO_REPETITION']}")
        for m,s,wanted in cases:
            prior=existing(results,m,s,env,wanted)
            if prior:print(f'SKIP {m} {s}: {prior}')
            else:print(f'NEXT {m} {s}; {case_label(m,s,env,wanted)}')
    if dry:
        plan();return 0
    if not env.get('OAR_JOB_ID'):
        raise SystemExit('Run inside a prepared OAR reservation; use AUTO_DRY_RUN=1 for planning')
    # Common campaign lock across all three families. Never delete ownership markers.
    logs=ROOT/'auto_logs';logs.mkdir(exist_ok=True)
    with (logs/'campaign.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise SystemExit('Another campaign is active')
        os.environ.update(env)
        safe_nodes(env)
        stamp=lambda:datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        with (logs/f'{args.family}_{stamp()}_{os.getpid()}.log').open('x',buffering=1) as log:
            def emit(line):
                print(line,flush=True);log.write(line+'\n')
            child=None;interrupted=0
            def stop(sig,frame):
                nonlocal interrupted
                interrupted=sig
                if child is not None and child.poll() is None:
                    try:os.killpg(child.pid,sig)
                    except ProcessLookupError:pass
            previous={sig:signal.signal(sig,stop) for sig in (signal.SIGINT,signal.SIGTERM)}
            launched=skipped=failed=0
            try:
                emit(f'{args.family}: {len(cases)} planned cases; MAX_SECONDS={env["MAX_SECONDS"]}')
                for method,mode,wanted in cases:
                    if interrupted:return 128+interrupted
                    prior=existing(results,method,mode,env,wanted)
                    if prior:
                        emit(f'SKIP {method} {mode}: {prior}');skipped+=1;continue
                    need=int(env['MAX_SECONDS'])+int(env['AUTO_START_BUFFER_S'])+int(env['E2_SHUTDOWN_GRACE'])
                    left=remaining(env)
                    if left<need:
                        emit(f'PAUSE: reservation remaining {left}s; need {need}s. Resume in another prepared reservation.');return 3
                    safe_nodes(env)
                    if interrupted:return 128+interrupted
                    pair=f'{case_label(method,mode,env,wanted)}_{stamp()}_{time.time_ns()}'
                    cmd=[str(ROOT/args.family/'run.sh'),'--trace',str(trace),'--rate-scale',env['AUTO_RATE_SCALE']]
                    child_env={**env,'METHOD':method,'CASE':mode,'E3_PAIR_ID':pair}
                    emit(f'NEXT {method} {mode}; pair={pair}')
                    launched+=1
                    child=subprocess.Popen(cmd,cwd=ROOT,env=child_env,stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
                    if interrupted:stop(interrupted,None)
                    for line in child.stdout:emit(line.rstrip('\n'))
                    child.stdout.close();rc=child.wait();child=None
                    if rc:failed+=1;emit(f'FAILED ({rc}) {method} {mode}; raw results preserved')
                    else:emit(f'FINISHED {method} {mode}')
                    if interrupted:return 128+interrupted
                    if rc<0 or rc>=128:return 1
                    safe_nodes(env)
                emit(f'Campaign finished: launched={launched} skipped={skipped} failed={failed}')
                return int(bool(failed))
            finally:
                for sig,handler in previous.items():signal.signal(sig,handler)


if __name__=='__main__':
    try:raise SystemExit(main())
    except (RuntimeError,OSError,ValueError,KeyError,subprocess.SubprocessError) as exc:
        raise SystemExit(f'Campaign blocked: {exc}')

