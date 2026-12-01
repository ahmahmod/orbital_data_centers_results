# E2_FULL_METRICS_V1
#!/usr/bin/env python3
"""Four-GPU E2 coordinator with remote PID ownership and trustworthy exit status.

Works with existing run.sh, remote.py, train.py, train_flower.py and analyze.py.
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
    is_worker = any(name in raw for name in ('train.py', 'ring_train.py', 'gossip_tcp_train.py', 'nccl_train.py', 'train_flower.py', 'tc_agent.py'))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=['ddp', 'gossip8', 'gossip64', 'diloco8', 'diloco64', 'fl8', 'fl64'], required=True)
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
    p.add_argument('--trace', default=str(ROOT / 'traces/directed_trace_4workers.csv'))
    p.add_argument('--master-port', type=int, default=29527)
    p.add_argument('--eval-every', type=int, default=100)
    p.add_argument('--eval-steps',type=int,default=int(os.getenv('E3_EVAL_STEPS','128')))
    p.add_argument('--flower-rounds', type=int, default=int(os.getenv('E2_FLOWER_ROUNDS', '500')))
    p.add_argument('--eval-interval-s',type=float,default=float(os.getenv('E2_EVAL_INTERVAL_S','300')))
    p.add_argument('--resource-interval-s',type=float,default=float(os.getenv('E2_RESOURCE_INTERVAL_S','2')))
    p.add_argument('--comm-timeout', type=int, default=int(os.getenv('E2_COMM_TIMEOUT', '900')))
    a = p.parse_args()
    h=int(''.join(c for c in a.method if c.isdigit()) or '1')
    if (a.method in ('ddp','diloco8','diloco64') or (a.method.startswith('gossip') and os.getenv('E3_GOSSIP_TRANSPORT')=='tcp')) and (a.eval_steps<1 or a.eval_steps%h):
        raise ValueError('eval-steps must be positive and a multiple of H')
    if a.e3_margin_s<0 or a.e3_estimate_factor<=0:raise ValueError('Invalid E3 contact estimator')
    if a.comm_timeout <= 0:
        raise ValueError('comm-timeout must be positive')
    if a.flower_rounds <= 0:
        raise ValueError('flower-rounds must be positive')
    if not 60 <= a.max_seconds <= 18000:
        raise RuntimeError('Duration must be between 60 and 18000 seconds')
    if a.shutdown_grace < 60:
        raise RuntimeError('Shutdown grace must be >= 60 seconds')
    if a.startup_ready_timeout<=0:raise ValueError('Startup readiness timeout must be positive')
    if a.startup_lead < 60:
        raise RuntimeError('Startup lead must be >= 60 seconds')

    # Synchronous learning methods share the startup/replay harness, but
    # the decentralized branch defaults to the explicit TCP ring transport.
    synchronous_nccl = a.method == 'ddp' or a.method.startswith('diloco')
    transport=os.getenv('E3_SYNC_TRANSPORT','ring')
    if synchronous_nccl and transport not in ('ring','nccl'):
        raise ValueError('E3_SYNC_TRANSPORT must be ring or nccl')
    gossip_transport=os.getenv('E3_GOSSIP_TRANSPORT','gloo')
    if gossip_transport not in ('gloo','tcp'):raise ValueError('E3_GOSSIP_TRANSPORT must be gloo or tcp')
    gossip_tcp=a.method.startswith('gossip') and gossip_transport=='tcp'
    ring_sync=synchronous_nccl and transport=='ring'
    ring_data=ring_sync or gossip_tcp
    ready_start=synchronous_nccl or gossip_tcp
    native_nccl=synchronous_nccl and transport=='nccl'
    ring_env=dict(E3_RING_PORT=str(a.master_port+1),
        E3_RING_FRAME_BYTES='1048576',E3_RING_MAX_INFLIGHT='32',E3_RING_VERBOSE='1',E3_RING_WINDOW_LOG_EVERY='128',E3_RING_MARGIN_S='.5',
        E3_RING_FACTOR=str(a.e3_estimate_factor),E3_RING_OPEN_GUARD_S='.25',
        E3_RING_MIN_TRANSFER_S='.02',E3_RING_CONNECT_TIMEOUT_S='180',
        E3_RING_DRAIN_GUARD_S='2',
        E3_RING_DRAIN_TIMEOUT_S=str(min(240.,a.shutdown_grace-10.)))
    ring_env={key:os.getenv(key,value) for key,value in ring_env.items()}
    if ring_data:
        port=int(ring_env['E3_RING_PORT'])
        if not 1<=port<=65535 or port==a.master_port:
            raise ValueError('E3_RING_PORT must be valid and distinct from Gloo master port')
        drain=float(ring_env['E3_RING_DRAIN_TIMEOUT_S'])
        guard=float(ring_env['E3_RING_DRAIN_GUARD_S'])
        if not 0<=guard<drain<a.shutdown_grace:
            raise ValueError('Ring drain guard < timeout < runner shutdown grace required')
    gloo_defaults=dict(E3_GLOO_POLICY='adaptive_v1',E3_GLOO_MARGIN_S='15',
        E3_GLOO_MIN_TRANSFER_S='.05',E3_GLOO_OPEN_GUARD_S='.25',
        E3_GLOO_OBSERVED_FACTOR='1.5',E3_GLOO_OBSERVED_WINDOW='32',
        E3_GLOO_OBSERVED_MAX_AGE_S='120',E3_GLOO_OBSERVED_QUANTILE='.9',
        E3_GLOO_QUEUE_POLICY='latest')
    gloo_env={k:os.getenv(k,v) for k,v in gloo_defaults.items()}
    native_gloo=a.method.startswith('gossip') and not gossip_tcp
    batch_env = dict(E3_GRANT_MAX_OPS='32', E3_LOCAL_STEP_BUDGET_S='.25',
        E3_NCCL_ESTIMATOR='adaptive_v1', E3_COMPUTE_FACTOR='1.5',
        E3_OBSERVED_FACTOR='1.5', E3_MIN_TRANSFER_S='.5',
        E3_OBSERVED_WINDOW='32', E3_OBSERVED_MAX_AGE_S='120', E3_OBSERVED_QUANTILE='.9',
        E3_CONTACT_OPEN_GUARD_S='.25', E3_LAUNCH_GUARD_S='.25',
        E3_CONTROL_POLL_S='.05', E3_RENDEZVOUS_TIMEOUT='180')
    batch_env = {key:os.getenv(key,value) for key,value in batch_env.items()}
    reactive_env = dict(E3_REACTIVE_STOP_CHECK_OPS=os.getenv('E3_REACTIVE_STOP_CHECK_OPS','32'),
                        E3_REACTIVE_STOP_TIMEOUT_S=os.getenv('E3_REACTIVE_STOP_TIMEOUT_S','0'))
    if native_nccl and a.schedule_mode=='off' and int(reactive_env['E3_REACTIVE_STOP_CHECK_OPS']) < 1:
        raise ValueError('E3_REACTIVE_STOP_CHECK_OPS must be positive')
    if native_nccl and a.schedule_mode=='aware' and int(batch_env['E3_GRANT_MAX_OPS']) < 1:
        raise ValueError('E3_GRANT_MAX_OPS must be positive')
    topology_policy=os.getenv('E3_NCCL_TOPOLOGY','ring_strict' if a.schedule_mode=='aware' else 'ring_auto')
    if native_nccl and topology_policy not in ('ring_auto','ring_strict','full_mesh'):
        raise ValueError('E3_NCCL_TOPOLOGY must be ring_auto, ring_strict or full_mesh')
    topology_timeout=float(os.getenv('E3_NCCL_TOPOLOGY_TIMEOUT_S','60')) if native_nccl else 0
    topology_poll=float(os.getenv('E3_NCCL_TOPOLOGY_POLL_S','.5')) if native_nccl else .5
    x = read_state()
    nodes = sorted(x['nodes'], key=lambda n: n['rank'])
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
    technique = ('ddp' if a.method == 'ddp' else
                 'diloco' if a.method.startswith('diloco') else
                 'gossip' if a.method.startswith('gossip') else 'flower')
    default_result_root = ROOT / technique / 'results'
    trainer_path = ROOT / 'gossip_tcp_train.py' if gossip_tcp else ROOT / 'ring_train.py' if ring_sync else ROOT / technique / 'train.py'
    schedule_path = ROOT / 'communication' / 'contact_plan.py' if ring_data else ROOT / technique / 'schedule.py'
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
            'import torch, torchvision' + (',flwr' if a.method.startswith('fl') else '') + '; '
            'assert torch.cuda.is_available(); '
            'x=torch.ones((32,32),device="cuda"); y=x@x; torch.cuda.synchronize(); '
            'assert y.sum().item()==32768.0; '
            'print(torch.__version__,torch.cuda.get_device_name(0))'
        )
        print(host, ssh(host, shlex.join([str(python), '-c', probe]), timeout=100), flush=True)
        required_files = [trainer_path, schedule_path, ROOT / 'e3_schedule.py', ROOT / 'tc_agent.py', ROOT / 'e3_broker.py', trace]
        if ring_data:
            required_files += [ROOT / 'e3_startup.py', ROOT / 'communication' / '__init__.py',
                ROOT / 'communication' / 'transport.py', ROOT / 'communication' / 'ring_allreduce.py']
        if gossip_tcp:required_files += [ROOT / 'communication' / 'gossip_transport.py']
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
        training_profile=('E3_async_gossip_tcp_v1' if gossip_tcp else 'E3_decentralized_tcp_ring_v2' if ring_sync else
                          'E3_native_nccl_frontend_control_v5' if native_nccl else
                          'E1_b_gossip_epoch_sync_v2' if a.method.startswith('gossip') else 'E1_aligned_v1'),
        validation_schedule=('every_step_checkpoint' if ready_start else 'every_epoch' if a.method.startswith('gossip') else 'wall_clock'),
        eval_steps=a.eval_steps if ready_start else None,
        ring_window_policy=('adaptive_contact_credit' if a.schedule_mode=='aware' else 'fixed_credit_reactive') if ring_data else None,
        validation_protocol=('worker_local_no_collective' if a.method.startswith('gossip') or synchronous_nccl
                            else 'framework_existing'),
        schedule_policy_file=str(schedule_path),
        trainer_file=str(trainer_path),
        sync_transport='tcp_ring' if ring_data else 'native_nccl' if native_nccl else None,
        ring_config=ring_env if ring_data else None,
        ring_stop_policy='independent_training_then_teardown_cancel' if gossip_tcp else 'in_band_sum_vote_with_post_horizon_drain' if ring_sync else None,
        nccl_algorithm='Ring' if native_nccl else None,
        nccl_topology_policy=topology_policy if native_nccl else None,
        control_transport='local_link_plan_teardown_only' if gossip_tcp else 'local_link_plan_in_band_stop' if ring_sync else 'frontend_tcp' if native_nccl else None,
        nccl_grant_config=batch_env if native_nccl and a.schedule_mode=='aware' else None,
        gloo_config=gloo_env if native_gloo else None,
        reactive_stop_config=reactive_env if native_nccl and a.schedule_mode=='off' else None,
        nccl_control_policy=('contact_batch_grants' if a.schedule_mode=='aware' else 'reactive_stop_only') if native_nccl else None,
        max_epochs=100, flower_rounds=a.flower_rounds if a.method.startswith('fl') else None,
        flower_steps_per_round=(8 if a.method=='fl8' else 64) if a.method.startswith('fl') else None,
        model='ResNet18_CIFAR_stem',
        outer_lr=float(os.getenv('E2_OUTER_LR', '0.3')),
        outer_momentum=float(os.getenv('E2_OUTER_MOMENTUM', '0.9')),
        seed=2026, batch_size=32, num_workers=a.num_workers, lr=0.1,
        lr_schedule='warmup5_cosine100', weight_decay=0.0005,
        amp_fp16=True, validation_source='train-holdout', val_size=5000,
        eval_interval_s=a.eval_interval_s,resource_interval_s=a.resource_interval_s,
        startup_mode='four_worker_readiness' if ready_start else 'legacy_fixed_epoch',
        startup_ready_timeout_s=a.startup_ready_timeout), indent=2))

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
                  'E3_SCHEDULE_MODE='+a.schedule_mode,
                  'E3_MARGIN_S='+str(a.e3_margin_s),
                  'E3_ESTIMATE_FACTOR='+str(a.e3_estimate_factor),
                  'E3_RUN_ID='+run_id,
                  'E3_RATE_SCALE='+str(a.rate_scale),
                   'E3_VERIFY_REPLAY=1',
                   'E3_STARTUP_READY_TIMEOUT='+str(a.startup_ready_timeout),
                   *[f'{key}={value}' for key,value in batch_env.items()],
                   *([f'{key}={value}' for key,value in gloo_env.items()] if native_gloo else []),
                   *[f'{key}={value}' for key,value in reactive_env.items()],
                   *([f'{key}={value}' for key,value in ring_env.items()]+['E3_RING_PEERS='+json.dumps([n['ip'] for n in nodes],separators=(',',':'))] if ring_data else []), *argv]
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

    try:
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

        if a.method.startswith('fl'):
            flower = [str(python), str(trainer_path), '--role', 'server',
                      '--server', nodes[0]['ip'] + ':8085', '--start', str(start),
                      '--duration', str(a.max_seconds), '--rounds', str(a.flower_rounds), '--steps-per-round',
                      '8' if a.method == 'fl8' else '64', '--data-root', str(dataset),
                      '--output', str(out), '--dataset', a.dataset,
                      '--round-timeout', str(a.comm_timeout),
                      '--eval-interval-s',str(a.eval_interval_s),'--resource-interval-s',str(a.resource_interval_s)]
            launch(nodes[0]['host'], 'flower_server', flower, out / 'flower_server.log')

        for n in nodes:
            rank = n['rank']
            if a.method.startswith('fl'):
                flower = [str(python), str(trainer_path), '--role', 'client',
                          '--rank', str(rank), '--server', nodes[0]['ip'] + ':8085',
                          '--start', str(start), '--duration', str(a.max_seconds),
                          '--rounds', str(a.flower_rounds), '--steps-per-round', '8' if a.method == 'fl8' else '64',
                          '--data-root', str(dataset), '--output', str(out), '--dataset', a.dataset,
                          '--round-timeout', str(a.comm_timeout),
                          '--eval-interval-s',str(a.eval_interval_s),'--resource-interval-s',str(a.resource_interval_s)]
                cmd = ['env', 'E2_NET_IFACE='+n['iface'], 'CUDA_VISIBLE_DEVICES=0', 'OMP_NUM_THREADS=2',
                       'PYTHONUNBUFFERED=1', *flower]
            else:
                env = dict(MASTER_ADDR=nodes[0]['ip'], MASTER_PORT=str(a.master_port),
                           NCCL_SOCKET_IFNAME=n['iface'], GLOO_SOCKET_IFNAME=n['iface'],
                           NCCL_IB_DISABLE='1', CUDA_VISIBLE_DEVICES='0',
                           OMP_NUM_THREADS='2', PYTHONUNBUFFERED='1')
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
                if ready_start:cmd+=['--eval-steps',str(a.eval_steps)]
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
            else:
                # The explicit ring uses exactly this order and reverse
                # ACK paths. No NCCL graph inference or control broker.
                ring_edges=sorted({(i,(i+1)%4) for i in range(4)} |
                                  {((i+1)%4,i) for i in range(4)})
                config['ring_topology']=dict(algorithm='async_tcp_gossip_ring' if gossip_tcp else 'explicit_tcp_ring',
                    order=list(range(4)),required_edges=ring_edges)
                print('E3 decentralized ring: 0->1->2->3->0; local TX/RX contact scheduling',flush=True)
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
            print(('RING' if ring_data else 'NCCL')+' AND ALL TC AGENTS READY; shared trace epoch='+str(start),flush=True)

        for rank in (range(4) if ring_data and int(ring_env['E3_RING_VERBOSE'])>=2 else [0]):
            threading.Thread(target=stream_rank0,args=(rank,),daemon=True).start()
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
            # For non-Flower methods, do not wait for them once every trainer
            # has completed successfully (e.g., after all 100 epochs).
            trainers = [t for t in tasks if t['role'].startswith('train')]
            if a.method.startswith('fl'):
                # Flower clients terminate after the fixed-round server shuts
                # down. Require the server's complete summary as well as all
                # five process exit codes before considering this run finished.
                server = next(t for t in tasks if t['role'] == 'flower_server')
                if server['proc'].poll() == 0 and len(trainers) == len(nodes) and all(
                    t['proc'].poll() == 0 for t in trainers
                ):
                    summary_path = out / 'summary.json'
                    try:
                        summary = json.loads(summary_path.read_text())
                        complete = (summary.get('status') == 'ok'
                            and int(summary.get('completed_rounds', -1)) == a.flower_rounds
                            and int(summary.get('evaluated_rounds', -1)) == a.flower_rounds)
                    except (OSError, ValueError, TypeError):
                        complete = False
                    if not complete:
                        failures.append('Flower workers exited but fixed-round summary is missing or incomplete')
                    else:
                        epochs_finished = True
                        print(f'FLOWER COMPLETE: {a.flower_rounds} rounds and global evaluations finished; '
                              'stopping contact replay and finalizing.', flush=True)
                    break
            elif len(trainers) == len(nodes) and all(t['proc'].poll() == 0 for t in trainers):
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
        for role_prefix in ('train','flower_server','tc'):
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
        for fp in logs:
            fp.close()
        stream_done.set()
        status = {str(t['path'].name): t['proc'].returncode for t in tasks}
        trainer_done=read_trainer_done() if ready_start else {}
        # Shared NFS metadata can lag the remote process exit. Wait briefly for
        # atomic trainer markers before declaring a clean run incomplete.
        if ready_start and epochs_finished and len(trainer_done)<4:
            marker_deadline=time.monotonic()+65
            while len(trainer_done)<4 and time.monotonic()<marker_deadline:
                time.sleep(1)
                trainer_done=read_trainer_done()
        training_clean=(len(trainer_done)==4 if ready_start else epochs_finished)
        reached_epochs=(training_clean and all(d.get('completed_epochs',0)>=100
                        and d.get('reason')=='epochs_completed' for d in trainer_done.values())
                        if ready_start else epochs_finished)
        if ready_start and not training_clean:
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
        if bad:failures.append(f'Nonzero process exits: {bad}')
        (out / 'execution_status.json').write_text(json.dumps(dict(
            return_codes=status, failures=failures, shutdown_warnings=shutdown_warnings,
            training_process_success=training_clean,
            completed_epochs_target=reached_epochs,
            trainer_completion=trainer_done,
            remote_processes_verified_gone=not remote_errors,
            shutdown_grace_s=a.shutdown_grace, wall_end=time.time(),
            run_id=run_id, success=(not failures),
            training_completed_early=(reached_epochs and (max(d['finished_unix'] for d in trainer_done.values())
                if trainer_done else time.time())<start+a.max_seconds),
            completion_reason=('flower_rounds_completed' if epochs_finished and a.method.startswith('fl') else
                               'epochs_completed' if reached_epochs else
                               'wall_budget_or_no_feasible_contact' if training_clean else
                               'interrupted' if interrupted else 'duration_or_failure')), indent=2))
        print('Log/output folder:', out, flush=True)
        subprocess.run([sys.executable, str(ROOT / 'analyze.py'), str(out)], check=False)
        subprocess.run([sys.executable, str(ROOT / 'plot_e2_full.py'), str(out)], check=False)
        subprocess.run([sys.executable, str(ROOT / 'e3_analyze.py'), str(out)], check=False)
    if failures:
        print('E2 FAILED:', *failures, sep='\n - ', file=sys.stderr)
        return 1
    print('E2 SUCCESS:', out, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
