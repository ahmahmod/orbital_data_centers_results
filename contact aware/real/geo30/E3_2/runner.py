# E2_FULL_METRICS_V1
#!/usr/bin/env python3
"""Four-GPU E2 coordinator with remote PID ownership and trustworthy exit status.

Coordinates native NCCL DDP/DiLoCo and native Gloo Gossip with shared replay.
Remote workers are launched in their own sessions, and are terminated by verified
PID/start-time after failure. Shaped tc agents perform their own qdisc cleanup.
No helper files or privileged remote daemons are required.
"""
import argparse
import datetime
import hashlib
import json
import os
import pathlib
import shlex
import signal
import socket
import ipaddress
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from remote import ROOT, read_state, ssh, remote_argv, route_guard
from network_select import validate_shared_routes
from e3_startup import ready_status, publish_start, failure_status
from e3_broker import Broker, ControlClient
from e3_topology import resolve_topology
from plan_config import satellites, trace_path, validate_satellites
from native_config import (METHODS, family, eval_steps, NCCL_PROFILE, GLOO_PROFILE, DDP_ADAPTIVE_TIMING,
                           BATCH_DEFAULTS, REACTIVE_DEFAULTS, GLOO_DEFAULTS, env_options, validate_options,
                           validate_learning, learning_metadata)


def sq(s):
    return shlex.quote(str(s))


def remote_pid_wrapper(argv, marker, cwd):
    """Start a remote session leader and save its PID + /proc start ticks.

    setsid -w waits for the child exit; exec causes session leader to become
    the requested worker process. The marker is local to the remote node.
    """
    body = (
        'set -e; '
        'printf "%s %s\\n" "$$" "$(awk \'{print $22}\' /proc/$$/stat)" > ' + sq(marker) + '; '
        'exec ' + shlex.join(map(str, argv))
    )
    return 'cd ' + sq(cwd) + ' && exec setsid -w bash -c ' + sq(body)


# Runs on the target node. Marker PID is trusted only when it still denotes
# the same process, process group leader, and command belonging to this run.
REMOTE_STOP = r'''
import os, pathlib, signal, sys, time
marker = pathlib.Path(sys.argv[1]); unique = sys.argv[2]
if not marker.exists():
    print('No remote PID marker:', marker)
    sys.exit(0)
try:
    pid_s, ticks = marker.read_text().strip().split()
    pid = int(pid_s)
    stat = pathlib.Path(f'/proc/{pid}/stat')
    if not stat.exists():
        marker.unlink(missing_ok=True); sys.exit(0)
    # account for parentheses in /proc/PID/stat comm field
    rest = stat.read_text().rsplit(')', 1)[1].strip().split()
    if rest[0]=='Z':
        marker.unlink(missing_ok=True);sys.exit(0)
    actual_ticks = rest[19]  # proc stat field 22
    raw = pathlib.Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
    is_worker = any(name in raw for name in ('train.py', 'nccl_train.py', 'tc_agent.py'))
    if actual_ticks != ticks or unique not in raw or not is_worker or os.getpgid(pid) != pid:
        print('REFUSING: PID identity did not match', marker, pid, raw[:200], file=sys.stderr)
        sys.exit(7)
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if not stat.exists() or stat.read_text().rsplit(')',1)[1].split()[0]=='Z':
            break
        time.sleep(0.2)
    if stat.exists():
        # Force-stop only the verified same process group after grace period.
        if stat.read_text().rsplit(')', 1)[1].strip().split()[19] == ticks and os.getpgid(pid) == pid:
            print('Escalating to SIGKILL:', pid, file=sys.stderr)
            os.killpg(pid, signal.SIGKILL)
    deadline=time.monotonic()+5
    while stat.exists() and time.monotonic()<deadline:
        if stat.read_text().rsplit(')',1)[1].split()[0]=='Z':break
        time.sleep(.1)
    if stat.exists() and stat.read_text().rsplit(')',1)[1].split()[0]!='Z':
        raise RuntimeError('Verified worker still alive after SIGKILL')
    marker.unlink(missing_ok=True)
except (ProcessLookupError,FileNotFoundError):
    marker.unlink(missing_ok=True)
except Exception as e:
    print('Remote termination error:', repr(e), file=sys.stderr)
    sys.exit(8)
'''

# Verify a run-scoped remote process marker without signaling anything.
REMOTE_ALIVE = r'''
import pathlib,sys
p=pathlib.Path(sys.argv[1])
try:
    pid,ticks=p.read_text().split()
    stat=pathlib.Path('/proc')/pid/'stat'
    fields=stat.read_text().rsplit(')',1)[1].split()
    print('alive' if fields[19]==ticks and fields[0]!='Z' else 'gone')
except FileNotFoundError:
    print('gone')
'''


def gossip_epoch_target(out,rank,epochs):
    # Verify the actual final recorded validation, not just a successful SSH exit.
    import csv
    try:
        with (out/f'validation_rank{rank}.csv').open(newline='') as fp:
            return any(int(row.get('completed_epochs') or float(row['epoch']))>=epochs for row in csv.DictReader(fp))
    except (OSError,ValueError,KeyError):return False


from tcp_monitor import config as tcp_config
from adaptive_config import (resolve as resolve_extensions, worker_env as extension_env,
                             resolve_tcp_retries2, kernel_tcp_timeout_s, max_ring_outage)

TCP_SYSCTLS=('net.ipv4.tcp_retries1','net.ipv4.tcp_retries2','net.ipv4.tcp_syn_retries',
             'net.ipv4.tcp_keepalive_time','net.ipv4.tcp_keepalive_intvl','net.ipv4.tcp_keepalive_probes',
             'net.ipv4.tcp_congestion_control','net.ipv4.tcp_sack','net.ipv4.tcp_frto')

def tcp_kernel_snapshot(host):
    """Read-only kernel TCP settings that govern behavior across long outages."""
    raw=ssh(host,'for k in '+' '.join(TCP_SYSCTLS)+'; do printf "%s=%s\\n" "$k" "$(sysctl -n $k 2>/dev/null)"; done; '
            'printf "kernel=%s\\n" "$(uname -r)"',timeout=25)
    return dict(line.split('=',1) for line in raw.splitlines() if '=' in line)

def set_tcp_retries2(host,value):
    cmd=('if [ "$(id -u)" = 0 ]; then sysctl -qw net.ipv4.tcp_retries2={v}; '
         'elif command -v sudo-g5k >/dev/null; then sudo-g5k sysctl -qw net.ipv4.tcp_retries2={v}; '
         'else sudo -n sysctl -qw net.ipv4.tcp_retries2={v}; fi; sysctl -n net.ipv4.tcp_retries2').format(v=int(value))
    got=ssh(host,cmd,timeout=25).strip().splitlines()[-1]
    if int(got)!=int(value):raise RuntimeError(f'tcp_retries2 on {host} is {got}, expected {value}')

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--max-seconds', type=int, default=3600)
    p.add_argument('--schedule-mode', choices=['off','aware'], default='aware')
    p.add_argument('--e3-margin-s', type=float, default=float(os.getenv('E3_MARGIN_S','15')))
    p.add_argument('--e3-estimate-factor', type=float, default=float(os.getenv('E3_ESTIMATE_FACTOR','2')))
    p.add_argument('--startup-lead', type=int, default=150)
    p.add_argument('--startup-ready-timeout', type=float, default=float(os.getenv('E3_STARTUP_READY_TIMEOUT','1800')))
    p.add_argument('--shutdown-grace', type=int, default=int(os.getenv('E2_SHUTDOWN_GRACE', '300')))
    p.add_argument('--apply', action='store_true')
    p.add_argument('--rate-scale', type=float, default=1)
    p.add_argument('--out', default='')
    p.add_argument('--python', default=os.getenv('E2_PYTHON', str(ROOT.parents[1] / '.venv/bin/python')))
    p.add_argument('--dataset', default='cifar100', choices=['cifar100', 'synthetic'])
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--trace', default=str(trace_path()))
    p.add_argument('--master-port', type=int, default=29527)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--eval-steps',type=int,default=None)
    p.add_argument('--eval-interval-s',type=float,default=float(os.getenv('E2_EVAL_INTERVAL_S','300')))
    p.add_argument('--resource-interval-s',type=float,default=float(os.getenv('E2_RESOURCE_INTERVAL_S','2')))
    p.add_argument('--comm-timeout', type=int, default=int(os.getenv('E2_COMM_TIMEOUT', '900')))
    p.add_argument('--epochs',type=int,default=int(os.getenv('MAX_EPOCHS','100')))
    p.add_argument('--lr-schedule-epochs',type=int,default=int(os.environ['LR_SCHEDULE_EPOCHS']) if os.getenv('LR_SCHEDULE_EPOCHS') else None)
    p.add_argument('--warmup-epochs',type=int,default=int(os.getenv('WARMUP_EPOCHS','5')))
    p.add_argument('--lr',type=float,default=float(os.getenv('LEARNING_RATE','0.1')))
    p.add_argument('--min-lr',type=float,default=float(os.getenv('MIN_LEARNING_RATE','0.0001')))
    a = p.parse_args()
    if a.lr_schedule_epochs is None:a.lr_schedule_epochs=a.epochs
    validate_learning(a.epochs,a.lr_schedule_epochs,a.warmup_epochs,a.lr,a.min_lr)
    learning=learning_metadata(a.epochs,a.lr_schedule_epochs,a.warmup_epochs,a.lr,a.min_lr)
    if a.eval_steps is None:a.eval_steps=eval_steps(a.method)
    h=int(''.join(c for c in a.method if c.isdigit()) or '1')
    if a.method.startswith('gossip') and a.eval_steps<0:raise ValueError('Gossip eval steps must be nonnegative')
    if not a.method.startswith('gossip') and (a.eval_steps<1 or a.eval_steps%h):
        raise ValueError('eval-steps must be positive and a multiple of H')
    if a.e3_margin_s<0 or a.e3_estimate_factor<=0:raise ValueError('Invalid E3 contact estimator')
    if a.comm_timeout <= 0:
        raise ValueError('comm-timeout must be positive')
    if not 60 <= a.max_seconds <= 36000:
        raise RuntimeError('Duration must be between 60 and 36000 seconds')
    if a.shutdown_grace < 60:
        raise RuntimeError('Shutdown grace must be >= 60 seconds')
    if a.startup_ready_timeout<=0:raise ValueError('Startup readiness timeout must be positive')
    if a.startup_lead < 60:
        raise RuntimeError('Startup lead must be >= 60 seconds')

    # Native data backends only; retain the NCCL frontend control broker.
    native_nccl=not a.method.startswith('gossip')
    native_gloo=not native_nccl
    tcpcfg=tcp_config(enabled=native_nccl)
    ready_start=native_nccl
    if os.getenv('E3_SYNC_TRANSPORT','nccl')!='nccl':
        raise ValueError('E3_SYNC_TRANSPORT must be nccl in this branch')
    if os.getenv('E3_GOSSIP_TRANSPORT','gloo')!='gloo':
        raise ValueError('E3_GOSSIP_TRANSPORT must be gloo in this branch')
    batch_env=env_options(BATCH_DEFAULTS)
    reactive_env=env_options(REACTIVE_DEFAULTS)
    gloo_env=env_options(GLOO_DEFAULTS)
    validate_options({**batch_env,**reactive_env,**gloo_env})
    topology_policy=os.getenv('E3_NCCL_TOPOLOGY','ring_strict')
    if native_nccl and topology_policy not in ('ring_auto','ring_strict','full_mesh'):
        raise ValueError('E3_NCCL_TOPOLOGY must be ring_auto, ring_strict or full_mesh')
    topology_timeout=float(os.getenv('E3_NCCL_TOPOLOGY_TIMEOUT_S','60')) if native_nccl else 0
    topology_poll=float(os.getenv('E3_NCCL_TOPOLOGY_POLL_S','.5')) if native_nccl else .5
    x = read_state()
    nodes = sorted(x['nodes'], key=lambda n: n['rank'])
    # E3_2 maps the same four physical GPU workers to orbital satellite IDs.
    # Copy rather than mutating the reservation's stored deployment mapping.
    orbital_sats=satellites()
    nodes=[dict(n, sat=orbital_sats[int(n['rank'])]) for n in nodes]
    mode = x.get('network_mode', 'kavlan')
    if mode not in ('kavlan', 'selective_tc'):
        raise RuntimeError('Unsupported network mode')
    if len(nodes) != 4 or [n['rank'] for n in nodes] != list(range(4)):
        raise RuntimeError('Exactly four ranks 0..3 required')
    if len({n['iface'] for n in nodes}) != 1:
        raise RuntimeError('E2 requires a common experimental interface name')
    if mode == 'selective_tc':
        validate_shared_routes(nodes)
    if a.apply and os.getenv('E2_CONFIRM_SHAPING') != '1':
        raise RuntimeError('Set E2_CONFIRM_SHAPING=1 before changing network qdiscs')
    if a.apply and mode == 'selective_tc' and os.getenv('E2_CONFIRM_SHARED_TC') != '1':
        raise RuntimeError('Set E2_CONFIRM_SHARED_TC=1 before changing the management NIC')

    trace = pathlib.Path(a.trace).resolve()
    python = pathlib.Path(os.path.abspath(a.python))  # DO NOT resolve venv symlink!
    if not trace.is_file():
        raise RuntimeError(f'Contact trace missing: {trace}')
    validate_satellites(trace,orbital_sats)
    # Optional adaptive contact-aware control (DiLoCo); None = baseline.
    extensions=resolve_extensions(os.environ,a.method,a.schedule_mode,trace,orbital_sats,
                                  a.max_seconds,a.eval_steps)
    ring_outage=max_ring_outage(trace,orbital_sats,a.max_seconds)
    tcp_retries2=resolve_tcp_retries2(os.getenv('E3_TCP_RETRIES2','keep'),a.comm_timeout)
    if a.comm_timeout<ring_outage:
        print(f'WARNING: comm timeout {a.comm_timeout}s < longest ring outage {ring_outage:.0f}s; '
              'an unscheduled collective/Gloo send can time out during an outage',flush=True)
    if not python.is_file():
        raise RuntimeError(f'Virtual environment Python missing: {python}')
    dataset = ROOT.parents[1] / 'data'
    if a.dataset == 'cifar100':
        # Verify split checksums before scheduling any worker or tc replay.
        verify = [str(python), '-c',
            'from torchvision.datasets import CIFAR100; import sys; '
            'CIFAR100(sys.argv[1],train=True,download=False); '
            'CIFAR100(sys.argv[1],train=False,download=False)', str(dataset)]
        proc=subprocess.run(verify,capture_output=True,text=True,timeout=120)
        if proc.returncode:
            raise RuntimeError('CIFAR-100 missing or corrupt at '+str(dataset)
                +'; verify using torchvision: '+proc.stderr[-900:])

    # All results belong to their technique (including direct runner.py calls).
    technique = family(a.method)
    default_result_root = ROOT / technique / 'results'
    trainer_path = ROOT / technique / 'train.py'
    schedule_path = ROOT / technique / 'schedule.py'
    if not trainer_path.is_file() or not schedule_path.is_file():
        raise RuntimeError(f'Incomplete technique directory: {technique}')

    out = (pathlib.Path(a.out).resolve() if a.out else
           default_result_root / ('E3_1_' + a.method + '_' + a.schedule_mode + '_' +
           datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    if out.exists():
        raise RuntimeError(f'Output directory already exists: {out}')

    # Fail before any tc changes if an old root qdisc is still present.
    if a.apply:
        for n in nodes:
            q = ssh(n['host'], 'tc qdisc show dev ' + sq(n['iface']))
            if any(line.startswith('qdisc htb 1: root') for line in q.splitlines()):
                raise RuntimeError(f"Stale HTB 1: root qdisc on {n['host']}:{n['iface']}; inspect cleanup.sh")

    print('Four allocated workers:', [(n['host'], n['ip'], n['iface']) for n in nodes], flush=True)
    for n in nodes:
        host = n['host']
        if mode == 'kavlan':
            route_guard(host, n['iface'])
        gpu = ssh(host, 'nvidia-smi --query-gpu=name --format=csv,noheader | head -1')
        if not gpu:
            raise RuntimeError(f'No NVIDIA GPU on {host}')
        # Real CUDA computation, not just is_available(). Catches P100/V100/Blackwell wheel mismatches.
        probe = (
            'import torch, torchvision; '
            'assert torch.cuda.is_available(); '
            'x=torch.ones((32,32),device="cuda"); y=x@x; torch.cuda.synchronize(); '
            'assert y.sum().item()==32768.0; '
            'print(torch.__version__,torch.cuda.get_device_name(0))'
        )
        print(host, ssh(host, shlex.join([str(python), '-c', probe]), timeout=100), flush=True)
        required_files = [trainer_path, schedule_path, ROOT / 'e3_schedule.py',
                          ROOT / 'native_config.py', ROOT / 'tc_agent.py',
                          ROOT / 'e1_training.py', ROOT / 'e2_metrics.py', ROOT / 'e3_broker.py',
                          ROOT / 'adaptive_config.py', trace]
        if tcpcfg['enabled']:
            required_files += [ROOT / 'tcp_monitor.py']
        if native_nccl:
            required_files += [ROOT / 'nccl_train.py', ROOT / 'e3_control.py', ROOT / 'e3_batch_control.py', ROOT / 'e3_reactive.py', ROOT / 'e3_startup.py', ROOT / 'e3_topology.py']
        for needed in required_files:
            ssh(host, 'test -r ' + sq(needed))
        if a.dataset == 'cifar100':
            ssh(host, 'test -d ' + sq(dataset / 'cifar-100-python'))
        if mode == 'kavlan':
            for peer in nodes:
                if peer is not n:
                    route_guard(host, n['iface'], peer['ip'], n['ip'])

    tcp_kernel={n['host']:tcp_kernel_snapshot(n['host']) for n in nodes}
    for host,values in tcp_kernel.items():
        try:limit=kernel_tcp_timeout_s(int(values.get('net.ipv4.tcp_retries2','15')))
        except ValueError:continue
        if tcp_retries2 is None and limit<ring_outage:
            print(f'WARNING: {host} tcp_retries2={values.get("net.ipv4.tcp_retries2")} aborts a TCP '
                  f'connection with unacknowledged data after ~{limit:.0f}s, shorter than the longest '
                  f'ring outage ({ring_outage:.0f}s). Set E3_TCP_RETRIES2=auto to keep sockets alive.',flush=True)
    out.mkdir(parents=True)
    (out / 'nodes.json').write_text(json.dumps(dict(
        nodes=nodes, oar_job_id=x['oar_job_id'], site=x['site'],
        vlan_id=x.get('vlan_id'), network_mode=mode), indent=2))
    start = time.time() + a.startup_lead
    (out / 'e2_run_config.json').write_text(json.dumps(dict(
        method=a.method, init_unix_s=start, duration_s=a.max_seconds, nodes=nodes,
        schedule_mode=a.schedule_mode, e3_margin_s=a.e3_margin_s,
        e3_estimate_factor=a.e3_estimate_factor, trace_file=str(trace),
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(),
        tc_applied=a.apply, network_mode=mode, rate_scale=a.rate_scale,
        dataset=a.dataset, comm_timeout_s=a.comm_timeout, shutdown_grace_s=a.shutdown_grace,
        training_profile=NCCL_PROFILE if native_nccl else GLOO_PROFILE,
        tcp_monitor=tcpcfg,
        validation_schedule='every_step_checkpoint' if a.eval_steps else 'every_epoch',
        eval_steps=a.eval_steps or None,
        validation_protocol='worker_local_no_collective',
        schedule_policy_file=str(schedule_path),
        trainer_file=str(trainer_path),
        sync_transport='native_nccl' if native_nccl else 'native_gloo',
        nccl_algorithm='Ring' if native_nccl else None,
        nccl_topology_policy=topology_policy if native_nccl else None,
        control_transport='frontend_tcp' if native_nccl else None,
        nccl_grant_config=batch_env if native_nccl and a.schedule_mode=='aware' else None,
        ddp_adaptive_timing=DDP_ADAPTIVE_TIMING if a.method=='ddp' and a.schedule_mode=='aware' and batch_env['E3_NCCL_ESTIMATOR']=='adaptive_v1' else None,
        gloo_config=gloo_env if native_gloo else None,
        reactive_stop_config=reactive_env if native_nccl and a.schedule_mode=='off' else None,
        nccl_control_policy=('contact_batch_grants' if a.schedule_mode=='aware' else 'reactive_stop_only') if native_nccl else None,
        **learning,
        model='ResNet18_CIFAR_stem',
        outer_lr=float(os.getenv('E2_OUTER_LR', '0.3')),
        outer_momentum=float(os.getenv('E2_OUTER_MOMENTUM', '0.9')),
        seed=2026, batch_size=32, num_workers=a.num_workers, weight_decay=0.0005,
        amp_fp16=True, validation_source='train-holdout', val_size=5000,
        eval_interval_s=a.eval_interval_s,resource_interval_s=a.resource_interval_s,
        startup_mode='four_worker_readiness' if ready_start else 'legacy_fixed_epoch',
        startup_ready_timeout_s=a.startup_ready_timeout,
        adaptive_control=extensions,
        anchor_validation_bn=('anchor_snapshot' if extensions else None),
        longest_ring_outage_s=ring_outage,
        tcp_retries2_policy=(None if tcp_retries2 is None else dict(
            requested=os.getenv('E3_TCP_RETRIES2'),value=tcp_retries2,
            kernel_give_up_s=kernel_tcp_timeout_s(tcp_retries2))),
        tcp_kernel_before=tcp_kernel), indent=2))

    run_id = uuid.uuid4().hex[:12]
    broker=None
    broker_token=uuid.uuid4().hex
    tasks = []
    logs = []
    stream_done = threading.Event()
    interrupted = False
    failures = []
    shutdown_warnings = []
    def on_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        print(f'Coordinator received signal {signum}; stopping remote workers...', flush=True)
    signal.signal(signal.SIGINT, on_interrupt)
    signal.signal(signal.SIGTERM, on_interrupt)

    def read_trainer_done():
        found={}
        for rank in range(4):
            try:
                d=json.loads((out/f'e3_trainer_done_rank{rank}.json').read_text())
                if d.get('run_id')==run_id and d.get('rank')==rank:
                    found[rank]=d
            except (OSError,ValueError,TypeError):pass
        return found

    def launch(host, role, argv, logpath):
        if role.startswith('train'):
            argv=['env', 'E3_TRACE='+str(trace),
                  'E3_WORKER_SATS='+','.join(orbital_sats),
                  'E3_SCHEDULE_MODE='+a.schedule_mode,
                  'E3_MARGIN_S='+str(a.e3_margin_s),
                  'E3_ESTIMATE_FACTOR='+str(a.e3_estimate_factor),
                  'E3_RUN_ID='+run_id,
                  'E3_RATE_SCALE='+str(a.rate_scale),
                   'E3_VERIFY_REPLAY=1',
                   'E3_STARTUP_READY_TIMEOUT='+str(a.startup_ready_timeout),
                   *[f'{key}={value}' for key,value in extension_env(extensions).items()],
                   *([f'{key}={value}' for key,value in {**batch_env,**reactive_env}.items()]
                     if native_nccl else [f'{key}={value}' for key,value in gloo_env.items()]), *argv]
        if broker and (role.startswith('train') or role.startswith('tc')):
            argv=['env','E3_CONTROL_ENDPOINT='+broker.endpoint,'E3_CONTROL_TOKEN='+broker_token,
                  'E3_RUN_ID='+run_id,*argv]
        marker = f'/tmp/e2_{run_id}_{role}.pid'
        if mode == 'selective_tc' and a.apply:
            argv = ['env', 'E2_CONFIRM_SHARED_TC=1', *argv]
        command = remote_pid_wrapper(argv, marker, ROOT)
        fp = open(logpath, 'w', buffering=1)
        logs.append(fp)
        proc = subprocess.Popen(remote_argv(host, command), stdout=fp,
                                stderr=subprocess.STDOUT, start_new_session=True)
        task = dict(host=host, role=role, marker=marker, proc=proc, path=logpath)
        tasks.append(task)
        return proc

    def stream_rank0(rank=0):
        path = out / f'train_rank{rank}.log'
        while not path.exists() and not stream_done.is_set():
            time.sleep(0.1)
        if not path.exists():
            return
        with open(path) as fp:
            while True:
                line = fp.readline()
                if line:
                    print(f'[rank{rank}] ' + line.rstrip(), flush=True)
                elif stream_done.is_set():
                    break
                else:
                    time.sleep(0.2)

    status = {}
    epochs_finished = False
    def launch_tc_agents():
        for n in nodes:
            cmd = [str(python), str(ROOT / 'tc_agent.py'), '--state', str(out / 'nodes.json'),
                   '--trace', str(trace), '--rank', str(n['rank']), '--start', str(start),
                   '--duration', str(a.max_seconds), '--out', str(out / f'replay_rank{n["rank"]}.csv'),
                   '--rate-scale', str(a.rate_scale)]
            if a.apply:
                cmd.append('--apply')
            launch(n['host'], f'tc{n["rank"]}', cmd, out / f'tc_rank{n["rank"]}.log')

    tcp_retries2_changed=[]
    tcp_restore_errors=[]
    try:
        if tcp_retries2 is not None:
            # Keep NCCL/Gloo sockets with unacknowledged data alive through the
            # longest outage; restored in finally. Applies node-wide (netns).
            for n in nodes:
                set_tcp_retries2(n['host'],tcp_retries2)
                tcp_retries2_changed.append(n['host'])
            print(f'tcp_retries2={tcp_retries2} on all workers (kernel give-up '
                  f'~{kernel_tcp_timeout_s(tcp_retries2):.0f}s)',flush=True)
        if native_nccl:
            override=os.getenv('E3_CONTROL_HOST')
            if override:
                frontend=socket.gethostbyname(override)
            else:
                # UDP connect selects the kernel's local route source without
                # sending packets. The frontend FQDN may resolve to a nonlocal IP.
                sources=set()
                for n in nodes:
                    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe_sock:
                        probe_sock.connect((n['ip'],9))
                        sources.add(probe_sock.getsockname()[0])
                if len(sources)!=1:
                    raise RuntimeError(f'Multiple frontend route sources: {sources}; set E3_CONTROL_HOST to a reachable local IPv4')
                frontend=sources.pop()
            print('E3 control bind address: '+frontend,flush=True)
            if ipaddress.ip_address(frontend).is_loopback or frontend in {n['ip'] for n in nodes}:
                raise RuntimeError('Control host must be a reachable frontend IPv4, not a shaped worker; set E3_CONTROL_HOST')
            broker=Broker(frontend,broker_token,out)
            # Verify the actual authenticated path from every worker BEFORE
            # any tc changes. Never silently fall back to cached NFS control.
            for n in nodes:
                probe=('from e3_broker import ControlClient; import sys; '
                       'c=ControlClient(sys.argv[1],sys.argv[2]); assert c.ping(); c.close()')
                ssh(n['host'],'cd '+sq(ROOT)+' && '+shlex.join([str(python),'-c',probe,broker.endpoint,broker_token]),timeout=20)
            print('E3 frontend control ready on '+broker.endpoint,flush=True)
        if not ready_start:
            launch_tc_agents()

        for n in nodes:
            rank = n['rank']
            env = dict(MASTER_ADDR=nodes[0]['ip'], MASTER_PORT=str(a.master_port),
                       NCCL_SOCKET_IFNAME=n['iface'], GLOO_SOCKET_IFNAME=n['iface'],
                       NCCL_IB_DISABLE='1', CUDA_VISIBLE_DEVICES='0',
                       OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
            env.update(E3_TCP_MONITOR=str(int(tcpcfg['enabled'])),E3_TCP_SAMPLE_INTERVAL_MS=str(tcpcfg['sample_ms']),E3_TCP_NSTAT_INTERVAL_MS=str(tcpcfg['nstat_ms']))
            if native_nccl:
                env.update(NCCL_ALGO='Ring',NCCL_DEBUG='INFO',NCCL_DEBUG_SUBSYS='INIT,GRAPH,NET',
                           NCCL_DEBUG_FILE=str(out/f'nccl_rank{rank}.log'))
            cmd = ['env', *[f'{k}={v}' for k, v in env.items()], str(python),
                   str(trainer_path), '--method', a.method, '--rank', str(rank),
                   '--world', '4', '--master', nodes[0]['ip'], '--port', str(a.master_port),
                   '--start', str(start), '--duration', str(a.max_seconds),
                   '--data-root', str(dataset), '--output', str(out),
                   '--num-workers', str(a.num_workers), '--dataset', a.dataset,
                   '--eval-every', str(1 if a.method.startswith('gossip') else a.eval_every), '--log-every', os.getenv('E2_LOG_EVERY', '20'),
                   '--comm-timeout', str(a.comm_timeout),
                   '--outer-lr', os.getenv('E2_OUTER_LR', '0.3'),
                   '--outer-momentum', os.getenv('E2_OUTER_MOMENTUM', '0.9'),
                   '--eval-interval-s',str(a.eval_interval_s),'--resource-interval-s',str(a.resource_interval_s)]
            cmd+=['--epochs',str(a.epochs),'--lr-schedule-epochs',str(a.lr_schedule_epochs),
                  '--warmup-epochs',str(a.warmup_epochs),'--lr',str(a.lr),'--min-lr',str(a.min_lr),
                  '--eval-steps',str(a.eval_steps)]
            launch(n['host'], f'train{rank}', cmd, out / f'train_rank{rank}.log')

        if ready_start:
            # No qdisc modification until all GPUs finish dataset/NCCL startup.
            wait_deadline=time.monotonic()+a.startup_ready_timeout
            while True:
                ready=ready_status(out,run_id)
                failed=failure_status(out,run_id)
                if failed:
                    raise RuntimeError('Synchronous trainer startup failure: '+str(failed))
                exited=[t for t in tasks if t['role'].startswith('train')
                        and t['proc'].poll() is not None]
                if exited:
                    raise RuntimeError('Synchronous worker exited before readiness: '+str([
                        (t['role'],t['host'],t['proc'].returncode) for t in exited]))
                if len(ready)==4:break
                if interrupted:raise RuntimeError('Coordinator interrupted during startup')
                if time.monotonic()>wait_deadline:
                    raise TimeoutError('Synchronous startup readiness timeout; '
                        'ready ranks='+str(sorted(ready))+
                        '; missing ranks='+str(sorted(set(range(4))-set(ready)))+
                        '; inspect train_rank*.log')
                time.sleep(.25)
            if native_nccl:
                def topology_alive():
                    if interrupted:raise RuntimeError('Coordinator interrupted during topology verification')
                    failed=failure_status(out,run_id)
                    exited=[t['role'] for t in tasks if t['role'].startswith('train') and t['proc'].poll() is not None]
                    if failed or exited:raise RuntimeError(f'Worker failed during topology verification: {failed}; exited={exited}')
                topology=resolve_topology(out,topology_policy,timeout_s=topology_timeout,
                    poll_s=topology_poll,check_alive=topology_alive,verify_connections=True)
                print(f"NCCL topology verification: {topology['verification_reason']}; attempts={topology['verification_attempts']}",flush=True)
            # Allocate the replay epoch only after topology verification.
            start=time.time()+a.startup_lead
            config_path=out/'e2_run_config.json'
            config=json.loads(config_path.read_text())
            config['init_unix_s']=start
            config['readiness_unix_s']={str(k):v['ready_unix'] for k,v in ready.items()}
            if native_nccl:
                config['nccl_topology']=topology
                topology_message=dict(run_id=run_id,**topology)
                client=ControlClient(broker.endpoint,broker_token)
                try:client.write('startup/topology',topology_message)
                finally:client.close()
                print(f"E3 NCCL topology: {topology['effective']}; required directed edges={len(topology['required_edges'])}",flush=True)
            config_path.write_text(json.dumps(config,indent=2))
            launch_tc_agents()
            # TC agents install qdiscs and filters before the first trace event.
            # Hold workers at readiness until all four replay agents are set up.
            expected_ready=('E2 tc installed:' if a.apply else 'E2 dry run:')
            while True:
                agents=[t for t in tasks if t['role'].startswith('tc')]
                ready_agents=[t for t in agents if expected_ready in
                             t['path'].read_text(errors='replace')]
                failed_agents=[t for t in agents if t['proc'].poll() is not None
                               and t not in ready_agents]
                if failed_agents:
                    raise RuntimeError('TC startup failed before trace epoch: '
                        +str([(t['role'],t['host'],t['proc'].returncode)
                              for t in failed_agents]))
                if len(ready_agents)==4:break
                if interrupted:raise RuntimeError('Coordinator interrupted during TC startup')
                if time.time()>=start-10:
                    raise TimeoutError('TC agents not ready before NCCL contact start; '
                        'ready='+str([t['role'] for t in ready_agents])+
                        '; inspect tc_rank*.log; workers were never released')
                time.sleep(.25)
            if time.time()>=start-5:
                raise TimeoutError('Too little time left before trace start; '
                                   'workers not released')
            publish_start(out,run_id,start)
            print('NCCL AND ALL TC AGENTS READY; shared trace epoch='+str(start),flush=True)

        threading.Thread(target=stream_rank0,args=(0,),daemon=True).start()
        print(f'Launched {len(tasks)} remote processes, start={start:.3f}, run={run_id}', flush=True)
        deadline = start + a.max_seconds + a.shutdown_grace
        print(f'Training ends at {start + a.max_seconds:.3f}; shutdown grace {a.shutdown_grace}s', flush=True)
        next_done_check=0.
        marker_seen=None
        while time.time() < deadline and not interrupted:
            status = {str(t['path'].name): t['proc'].poll() for t in tasks}
            if any(v is not None and v != 0 for v in status.values()):
                failures.append('One or more remote processes exited nonzero')
                break
            # Replay agents intentionally run for the full scheduled duration.
            # Do not wait for replay agents once every trainer
            # has completed successfully (e.g., after all 100 epochs).
            trainers = [t for t in tasks if t['role'].startswith('train')]
            if len(trainers) == len(nodes) and all(t['proc'].poll() == 0 for t in trainers):
                epochs_finished = True
                print('TRAINING COMPLETE: all four workers exited successfully; '
                      'stopping contact replay and finalizing this method.', flush=True)
                break
            if ready_start and time.monotonic()>=next_done_check:
                next_done_check=time.monotonic()+5
                if len(read_trainer_done())==4:
                    if marker_seen is None:
                        marker_seen=time.monotonic()
                        print('All trainers reported clean application completion; allowing SSH launchers to exit.',flush=True)
                    elif time.monotonic()-marker_seen>=10:
                        epochs_finished=True
                        break
            if all(v is not None for v in status.values()):
                break
            time.sleep(1)
        else:
            if not interrupted and any(t['proc'].poll() is None for t in tasks):
                if ready_start and len(read_trainer_done())==4:
                    epochs_finished=True
                    shutdown_warnings.append('Application completed; launcher exceeded graceful deadline')
                pending = [t['role'] + '@' + t['host'] for t in tasks if t['proc'].poll() is None]
                if not epochs_finished:failures.append(f'Experiment exceeded wall-clock deadline; pending: {pending}')
    except Exception as exc:
        failures.append(repr(exc))
        print('Coordinator error:', repr(exc), file=sys.stderr, flush=True)
    finally:
        if interrupted:
            failures.append('Coordinator interrupted')
        # Terminate active remote processes by verified PID, not just local SSH.
        # Stop training before tc, so tc has time to remove its own qdisc.
        print('FINALIZATION: stopping remaining training workers before tc agents', flush=True)
        def remote_stop(t):
            # Verify marker even when the local SSH launcher has already exited.
            command='python3 -c '+sq(REMOTE_STOP)+' '+sq(t['marker'])+' '+sq(str(out))
            try:
                result=ssh(t['host'],command,timeout=45)
                if result:print(f'Remote stop {t["host"]}/{t["role"]}: {result}',flush=True)
                return None
            except Exception as exc:
                return f'Remote stop failed {t["host"]}/{t["role"]}: {exc}'

        def close_ssh(t):
            proc=t['proc']
            if proc.poll() is not None:return
            try:proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                for sig in (signal.SIGTERM,signal.SIGKILL):
                    try:os.killpg(proc.pid,sig)
                    except ProcessLookupError:pass
                    try:proc.wait(timeout=3);break
                    except subprocess.TimeoutExpired:continue

        # Parallelize across nodes; keep training and replay termination ordered.
        stop_errors=[]
        for role_prefix in ('train','tc'):
            group=[t for t in tasks if t['role'].startswith(role_prefix)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                stop_errors.extend(x for x in pool.map(remote_stop,group) if x)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(close_ssh,tasks))

        def verify_remote(t):
            try:
                command='python3 -c '+sq(REMOTE_ALIVE)+' '+sq(t['marker'])
                result=ssh(t['host'],command,timeout=25).strip()
                return None if result=='gone' else f'Remote process not verified gone: {t["host"]}/{t["role"]}: {result}'
            except Exception as exc:
                return f'Cannot verify remote process {t["host"]}/{t["role"]}: {exc}'
        with ThreadPoolExecutor(max_workers=8) as pool:
            remote_errors=[x for x in pool.map(verify_remote,tasks) if x]
        failures.extend(remote_errors)
        # Transient SSH stop failure is a warning only if subsequent independent
        # checks establish that every process has exited and qdisc is clean.
        if remote_errors:failures.extend(stop_errors)
        else:shutdown_warnings.extend(stop_errors)
        if broker:broker.close()
        for host in tcp_retries2_changed:
            original=tcp_kernel.get(host,{}).get('net.ipv4.tcp_retries2','')
            try:
                if original.isdigit():set_tcp_retries2(host,int(original))
            except Exception as exc:
                tcp_restore_errors.append(f'{host}: {exc}')
        if tcp_restore_errors:
            shutdown_warnings.append('tcp_retries2 restore failed: '+'; '.join(tcp_restore_errors))
        for fp in logs:
            fp.close()
        stream_done.set()
        status = {str(t['path'].name): t['proc'].returncode for t in tasks}
        trainer_done=read_trainer_done()
        # Shared NFS metadata can lag the remote process exit. Wait briefly for
        # atomic trainer markers before declaring a clean run incomplete.
        if epochs_finished and len(trainer_done)<4:
            marker_deadline=time.monotonic()+65
            while len(trainer_done)<4 and time.monotonic()<marker_deadline:
                time.sleep(1)
                trainer_done=read_trainer_done()
        training_clean=(len(trainer_done)==4)
        reached_epochs=(training_clean and all(d.get('completed_epochs',0)>=a.epochs
                        and d.get('reason')=='epochs_completed' for d in trainer_done.values())
                        if ready_start else training_clean and all(d.get('completed_epochs',0)>=a.epochs for d in trainer_done.values()))
        if not training_clean:
            failures.append('Missing clean completion markers for ranks '+str(sorted(set(range(4))-set(trainer_done))))
        bad = {name: code for name, code in status.items() if code != 0}
        if training_clean:
            # tc_agent handles SIGTERM and removes its *own* qdisc in finally.
            # A remote SSH launcher may return a signal exit code even when
            # the agent confirms its cleanup; accept only verified cleanup.
            for t in tasks:
                if not t['role'].startswith('tc'):
                    continue
                name = t['path'].name
                if name not in bad:
                    continue
                content = t['path'].read_text(errors='replace')
                confirmed = ('E2 tc cleanup PASS:' in content if a.apply
                             else 'E2 dry run:' in content)
                if confirmed:
                    print(f'Replay agent {name} confirmed cleanup after early stop '
                          f'(launcher exit {bad[name]}).', flush=True)
                    bad.pop(name)
        if training_clean and not remote_errors:
            for name in list(bad):
                if name.startswith('train_rank') and bad[name] in (-9,-15,137,143):
                    shutdown_warnings.append(f'{name}: application completion marker verified; launcher exit {bad.pop(name)}')
        # Replay launcher signal exits are assessed after independent qdisc checks.
        cleanup_failure_start=len(failures)
        # Check for leftover E2-style qdisc and local tc-agent ownership marker.
        if a.apply:
            for n in nodes:
                try:
                    q = ssh(n['host'], 'tc qdisc show dev ' + sq(n['iface']) + '; test ! -e ' + sq('/run/e2_tc_'+n['iface']+'.json') + ' || echo E2_OWNERSHIP_MARKER_PRESENT',timeout=25)
                    if 'E2_OWNERSHIP_MARKER_PRESENT' in q:
                        failures.append(f"Residual E2 ownership marker on {n['host']}:{n['iface']}")
                    if any(line.startswith('qdisc htb 1: root') for line in q.splitlines()):
                        failures.append(f"Residual HTB qdisc on {n['host']}:{n['iface']}")
                except Exception as exc:
                    failures.append(f"Cannot verify qdisc on {n['host']}: {exc}")
        if training_clean and not remote_errors and len(failures)==cleanup_failure_start:
            for name in list(bad):
                if name.startswith('tc_rank') and bad[name] in (-9,-15,137,143):
                    shutdown_warnings.append(f'{name}: remote process gone and qdisc/ownership checked; launcher exit {bad.pop(name)}')
        monitor_failures=[]
        monitor_statuses=[]
        if tcpcfg['enabled']:
            for rank in range(4):
                try:
                    ms=json.loads((out/'tcp_monitor'/f'monitor_status_rank{rank}.json').read_text())
                    monitor_statuses.append(ms)
                    if not ms.get('complete'):raise RuntimeError(str(ms))
                except Exception as exc:monitor_failures.append(f'TCP monitor rank {rank} incomplete: {exc}')
        if bad:failures.append(f'Nonzero process exits: {bad}')
        (out / 'execution_status.json').write_text(json.dumps(dict(
            return_codes=status, failures=failures, shutdown_warnings=shutdown_warnings,
            training_process_success=training_clean,
            training_shutdown_success=not any(name.startswith('train_rank') for name in bad),
            tcp_monitor_complete=(not monitor_failures if tcpcfg['enabled'] else None),
            tcp_monitor_failures=monitor_failures, tcp_monitor_statuses=monitor_statuses,
            measurement_success=(not failures and not monitor_failures and not bad),
            completed_epochs_target=reached_epochs,
            trainer_completion=trainer_done,
            remote_processes_verified_gone=not remote_errors,
            shutdown_grace_s=a.shutdown_grace, wall_end=time.time(),
            run_id=run_id, success=(not failures),
            tcp_retries2_restored=(not tcp_restore_errors) if tcp_retries2_changed else None,
            training_completed_early=(reached_epochs and (max(d['finished_unix'] for d in trainer_done.values())
                if trainer_done else time.time())<start+a.max_seconds),
            completion_reason=('epochs_completed' if reached_epochs else
                               'wall_budget_or_no_feasible_contact' if training_clean else
                               'interrupted' if interrupted else 'duration_or_failure')), indent=2))
        print('Log/output folder:', out, flush=True)
        subprocess.run([sys.executable, str(ROOT / 'analyze.py'), str(out)], check=False)
        subprocess.run([sys.executable, str(ROOT / 'plot_e2_full.py'), str(out)], check=False)
        subprocess.run([sys.executable, str(ROOT / 'e3_analyze.py'), str(out)], check=False)
        if tcpcfg['enabled']:
            subprocess.run([sys.executable, str(ROOT / 'tcp_analyze.py'), str(out)], check=False)
    if failures:
        print('E2 FAILED:', *failures, sep='\n - ', file=sys.stderr)
        return 1
    if monitor_failures:
        print('E2 TRAINING SUCCESS; TCP MEASUREMENT INCOMPLETE:', *monitor_failures, sep='\n - ',flush=True)
        return 2
    print('E2 SUCCESS:', out, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

