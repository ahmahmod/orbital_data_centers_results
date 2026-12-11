#!/usr/bin/env python3
"""Manual CPU smoke test of the real nccl_train.py DiLoCo loop (no GPU, no tc).

Runs four local processes over Gloo with CUDA calls shimmed, the harness acting
as coordinator (readiness -> shared start), on a synthetic contact plan with
real geo30 satellite names. Exercises baseline AWARE, adaptive H and
hierarchical control end to end, then runs e3_analyze on each result.

  python3 tests/cpu_trainer_smoke.py [--variants base,ah,hier,both,hier_off] [--keep DIR]

Needs torch + torchvision (CPU is fine). Not part of the pytest suite: slow.
"""
import argparse
import csv
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SATS = ('SAT-000-009', 'SAT-000-010', 'SAT-013-020', 'SAT-013-019')
INTRA = {(0, 1), (1, 0), (2, 3), (3, 2)}
VARIANTS = {
    'base': ('aware', {}),
    'ah': ('aware', {'E3_ADAPTIVE_H': '1', 'E3_ADAPTIVE_H_MIN_DEFER_S': '2'}),
    'hier': ('aware', {'E3_HIERARCHICAL': '1', 'E3_HIER_GLOBAL_H': '16'}),
    'both': ('aware', {'E3_ADAPTIVE_H': '1', 'E3_HIERARCHICAL': '1', 'E3_HIER_GLOBAL_H': '16',
                       'E3_ADAPTIVE_H_MIN_DEFER_S': '2'}),
    'hier_off': ('off', {'E3_HIERARCHICAL_IN_OFF': '1', 'E3_HIER_GLOBAL_H': '16'}),
}

SHIM = '''
import torch, torch.distributed as _d
torch.cuda.is_available=lambda:True
torch.cuda.synchronize=lambda *a,**k:None
torch.cuda.set_device=lambda *a,**k:None
torch.cuda.memory_allocated=lambda *a,**k:0
torch.set_num_threads(1)
torch.Tensor.pin_memory=lambda self,*a,**k:self
import torch.utils.data._utils.pin_memory as _pm
_pm.pin_memory=lambda data,*a,**k:data
'''
SUBST = [("torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')", "torch.device('cpu')"),
         ("if device.type!='cuda':raise", "if False:raise"),
         ("backend='nccl'", "backend='gloo'"),
         ("device_id=torch.device('cuda:0'),", ""),
         ("dist.barrier(device_ids=[0])", "dist.barrier()")]


def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return s.getsockname()[1]


def write_trace(path, windows, duration):
    with path.open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['scenario_id', 'src', 'dst', 't_start_s', 't_end_s', 'available', 'rate_bps', 'prop_delay_ms'])
        for i in range(4):
            for j in range(4):
                if i != j:
                    for a, b, up in ([(0, duration, 1)] if (i, j) in INTRA else windows):
                        w.writerow(['cpu', SATS[i], SATS[j], a, b, up, 1e9 if up else 0, 1])


def run_variant(name, work, data, duration, windows, epochs):
    import adaptive_config as ac
    from e3_startup import ready_status, publish_start
    mode, flags = VARIANTS[name]
    out = work / name
    out.mkdir(parents=True)
    trace = work / 'trace.csv'
    write_trace(trace, windows, duration)
    eval_steps = 32
    cfg = ac.resolve(flags, 'diloco8', mode, trace, SATS, duration, eval_steps)
    run_id = f'cpu-{name}'
    trainer = work / 'nccl_train_cpu.py'
    src = (ROOT / 'nccl_train.py').read_text()
    for a, b in SUBST:
        assert a in src, a
        src = src.replace(a, b)
    trainer.write_text(SHIM + src.replace('#!/usr/bin/env python3\n', ''))
    start = time.time() + 3600  # replaced by the shared start below
    port = free_port()
    nodes = [dict(rank=r, sat=SATS[r], ip='127.0.0.1', host='localhost', iface='lo') for r in range(4)]
    (out / 'nodes.json').write_text(json.dumps(dict(nodes=nodes)))
    env = dict(os.environ, PYTHONPATH=str(ROOT), E3_TRACE=str(trace), E3_WORKER_SATS=','.join(SATS),
               E3_SCHEDULE_MODE=mode, E3_RUN_ID=run_id, E3_MARGIN_S='.5', E3_ESTIMATE_FACTOR='1',
               E3_VERIFY_REPLAY='0', E3_TCP_MONITOR='0', E3_CONTROL_POLL_S='.02', E3_RENDEZVOUS_TIMEOUT='120',
               E3_GRANT_MAX_OPS='4', E3_LOCAL_STEP_BUDGET_S='.5', E3_MIN_TRANSFER_S='.05',
               E3_CONTACT_OPEN_GUARD_S='.05', E3_LAUNCH_GUARD_S='.05', OMP_NUM_THREADS='1',
               NCCL_DEBUG_FILE=str(out / 'nccl_rank%RANK%.log'), **ac.worker_env(cfg))
    procs = []
    for r in range(4):
        e = dict(env, NCCL_DEBUG_FILE=str(out / f'nccl_rank{r}.log'))
        Path(e['NCCL_DEBUG_FILE']).write_text('NCCL INFO fake global log\n')
        cmd = [sys.executable, str(trainer), '--method', 'diloco8', '--rank', str(r), '--world', '4',
               '--master', '127.0.0.1', '--port', str(port), '--start', str(start), '--duration', str(duration),
               '--data-root', str(data), '--output', str(out), '--dataset', 'synthetic', '--num-workers', '0',
               '--epochs', str(epochs), '--warmup-epochs', '1', '--no-amp', '--eval-steps', str(eval_steps),
               '--comm-timeout', '300', '--log-every', '8']
        procs.append(subprocess.Popen(cmd, env=e, stdout=(out / f'train_rank{r}.log').open('w'),
                                      stderr=subprocess.STDOUT, cwd=ROOT))
    deadline = time.time() + 600
    while len(ready_status(out, run_id)) < 4:
        if any(p.poll() not in (None, 0) for p in procs) or time.time() > deadline:
            raise RuntimeError(f'{name}: startup failed; see {out}/train_rank*.log')
        time.sleep(.2)
    publish_start(out, run_id, time.time() + 2)
    for p in procs:
        p.wait(timeout=duration + 600)
    codes = [p.returncode for p in procs]
    (out / 'e2_run_config.json').write_text(json.dumps(dict(
        method='diloco8', schedule_mode=mode, init_unix_s=json.loads(
            (out / '.e3_control/startup/start.json').read_text())['start_unix'],
        duration_s=duration, nodes=nodes, trace_file=str(trace), validation_schedule='every_step_checkpoint',
        adaptive_control=cfg, sync_transport='native_nccl', trace_sha256='cpu', dataset='synthetic',
        seed=2026, model='ResNet18_CIFAR_stem', max_epochs=epochs, lr=.1, tc_applied=False, rate_scale=1)))
    (out / 'execution_status.json').write_text(json.dumps(dict(success=codes == [0] * 4)))
    return out, codes


def summarize(out):
    import e3_analyze
    rounds = [r for k in range(4) for r in csv.DictReader((out / f'diloco_rounds_rank{k}.csv').open())]
    kinds = {}
    for r in rounds:
        if r['rank'] == '0':
            kinds[r['kind']] = kinds.get(r['kind'], 0) + 1
    m = e3_analyze.metrics(out)['adaptive_control_metrics']
    val = list(csv.DictReader((out / 'validation_rank0.csv').open()))
    return dict(rounds_rank0=kinds, steps_in_outage=m['optimizer_steps_in_comm_outage'],
                effective_H_max=m['effective_global_H']['max'], gate_wait_s=m['mean_rank_gate_wait_s'],
                evaluated_models=sorted({v['evaluated_model'] for v in val}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variants', default='base,ah,hier,both,hier_off')
    ap.add_argument('--keep', type=Path)
    ap.add_argument('--duration', type=int, default=150)
    ap.add_argument('--epochs', type=int, default=200)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    os.environ.setdefault('E3_WORKER_SATS', ','.join(SATS))
    work = a.keep or Path(tempfile.mkdtemp(prefix='e3_cpu_smoke_'))
    work.mkdir(parents=True, exist_ok=True)
    # Contact 0-40 s, outage 40-100 s, contact 100-end: long enough to defer.
    windows = [(0, 40, 1), (40, 100, 0), (100, a.duration, 1)]
    failed = False
    for name in a.variants.split(','):
        out, codes = run_variant(name, work, work / 'data', a.duration, windows, a.epochs)
        ok = codes == [0] * 4
        failed |= not ok
        print(f'== {name}: exit={codes}', flush=True)
        if ok:
            print(json.dumps(summarize(out)), flush=True)
        else:
            print((out / 'train_rank0.log').read_text()[-3000:])
    print('results in', work)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
