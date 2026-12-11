"""Offline analysis smoke test on the real geo30 contact plan (no GPU)."""
import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import e3_analyze
import tcp_analyze
from plan_config import SETS, trace_path
from e2_metrics import STEP_FIELDS, VALIDATION_FIELDS, ROUND_FIELDS


def write(path, fields, rows):
    with path.open('w', newline='') as fp:
        w = csv.DictWriter(fp, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def make_run(root, name, adaptive, t0=1_000_000.):
    d = root / name
    d.mkdir()
    sats = SETS['geo30']
    duration = 3 * 3600
    trace = trace_path('geo30', 3)
    nodes = [dict(rank=r, sat=sats[r], ip=f'10.0.0.{r + 1}', host=f'h{r}', iface='eth1') for r in range(4)]
    ring = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2], [3, 0], [0, 3]]
    cfg = dict(method='diloco8', schedule_mode='aware', init_unix_s=t0, duration_s=duration, nodes=nodes,
               trace_file=str(trace), trace_sha256='x', dataset='cifar100', seed=2026, model='m',
               max_epochs=100, lr_schedule='w', lr=.1, tc_applied=True, rate_scale=1.,
               validation_schedule='every_step_checkpoint', sync_transport='native_nccl',
               nccl_topology=dict(detected_edges=ring, required_edges=ring),
               adaptive_control=(dict(adaptive_h=dict(max_local_steps=512), hierarchical=None) if adaptive else None),
               tcp_monitor=dict(sample_ms=100))
    (d / 'e2_run_config.json').write_text(json.dumps(cfg))
    (d / 'execution_status.json').write_text(json.dumps(dict(success=True)))
    # Contact windows of geo30 (first ring contact aligned to t=0): ~864 s up / ~2006 s down.
    up = lambda t: (t % 2869.5) < 863.6
    agg = []
    for r in range(4):
        steps, rounds, vals, res = [], [], [], []
        step, last = 0, 0
        for k in range(0, duration, 5):
            t = t0 + k
            if not up(k) and not adaptive:
                continue  # idle waiting for contact
            step += 8
            steps.append(dict(rank=r, step=step, unix_time_s=t, unix_s=t, compute_s=4.0,
                              gate_wait_s=0 if up(k) else 1.0, sync_s=.5 if up(k) else 0, intra_sync_s=0,
                              step_wall_s=5.0))
            if up(k):
                rounds.append(dict(rank=r, method='diloco8', kind='global', step=step, unix_s=t,
                                   effective_global_H=step - last, comm_s=.4, relative_drift=.1 + .001 * (step - last)))
                last = step
            elif step % 64 == 0:
                rounds.append(dict(rank=r, method='diloco8', kind='defer_local', step=step, unix_s=t))
            res.append(dict(unix_time_s=t, gpu_power_w=200 if up(k) or adaptive else 60, status='ok'))
            if step % 128 == 0:
                vals.append(dict(rank=r, step=step, elapsed_s=k, unix_time_s=t, val_accuracy=min(.7, step / 30000), val_s=1.))
                if r == 0:
                    agg.append(dict(step=step, elapsed_s=k, mean_accuracy=min(.7, step / 30000), complete=1, within_horizon=1))
        write(d / f'steps_rank{r}.csv', STEP_FIELDS, steps)
        write(d / f'diloco_rounds_rank{r}.csv', ROUND_FIELDS, rounds)
        write(d / f'validation_rank{r}.csv', VALIDATION_FIELDS, vals)
        write(d / f'resources_rank{r}.csv', ['unix_time_s', 'gpu_power_w', 'status'], res)
        tm = d / 'tcp_monitor'
        tm.mkdir(exist_ok=True)
        write(tm / f'nstat_rank{r}.csv', ['unix_s', 'counter', 'value'],
              [dict(unix_s=t0, counter='TcpExtTCPTimeouts', value=0),
               dict(unix_s=t0 + duration, counter='TcpExtTCPTimeouts', value=40)])
        write(tm / f'socket_stats_rank{r}.csv', ['rank', 'sample', 'unix_s', 'local', 'peer', 'cookie', 'backoff', 'rto', 'unacked',
                                                 'bytes_sent', 'bytes_acked', 'bytes_retrans'],
              [dict(rank=r, sample=i + 1, unix_s=t0 + 900 + i, local='10.0.0.1:1', peer='10.0.0.2:2', cookie='c',
                    backoff=min(i, 9), rto=200 * 2 ** min(i, 9), unacked=1, bytes_sent=i, bytes_acked=0, bytes_retrans=i)
               for i in range(20)])
        (tm / f'monitor_status_rank{r}.json').write_text(json.dumps(dict(complete=True)))
    write(d / 'validation_aggregate.csv', ['step', 'elapsed_s', 'mean_accuracy', 'complete', 'within_horizon'], agg)
    return d


class AnalysisTest(unittest.TestCase):
    def test_metrics_and_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, ah = make_run(root, 'aware', False), make_run(root, 'aware_ah', True)
            for d in (base, ah):
                summary = e3_analyze.metrics(d)
                tcp_analyze.analyze(d)
            m0 = json.loads((base / 'e3_summary.json').read_text())['adaptive_control_metrics']
            m1 = json.loads((ah / 'e3_summary.json').read_text())['adaptive_control_metrics']
            # Real satellite IDs: outages are found (old SAT-DEMO code found none).
            self.assertGreater(m0['comm_outage_s'], 5000)
            self.assertEqual(m0['contact_windows_total'], 4)
            self.assertEqual(m0['optimizer_steps_in_comm_outage'], 0)
            self.assertGreater(m1['optimizer_steps_in_comm_outage'], 0)
            self.assertGreater(m1['effective_global_H']['max'], m0['effective_global_H']['max'])
            self.assertGreater(m1['gpu_energy_j_total'], m0['gpu_energy_j_total'])
            tcp = json.loads((ah / 'tcp_analysis' / 'tcp_summary.json').read_text())
            self.assertEqual(tcp['nstat_deltas_total']['TcpExtTCPTimeouts'], 160)
            self.assertEqual(tcp['max_backoff'], 9)
            out = root / 'cmp'
            subprocess.run([sys.executable, str(ROOT / 'compare_runs.py'), str(base), str(ah), '--out', str(out)],
                           check=True, capture_output=True, text=True)
            rows = list(csv.DictReader((out / 'comparison.csv').open()))
            self.assertEqual([r['variant'] for r in rows], ['aware', 'aware+AH512'])
            self.assertIn('steps_in_outage', rows[0])


if __name__ == '__main__':
    unittest.main()
