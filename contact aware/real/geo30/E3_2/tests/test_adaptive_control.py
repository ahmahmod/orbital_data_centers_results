"""CPU tests for the optional adaptive-H and hierarchical control (no Torch/GPU)."""
import csv
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adaptive_config as ac
from e3_batch_control import BatchScheduler
from e3_reactive import ReactiveScheduler

SATS = ('SAT-000-009', 'SAT-000-010', 'SAT-013-020', 'SAT-013-019')
INTRA = {(0, 1), (1, 0), (2, 3), (3, 2)}


def write_trace(path, inter_windows, duration):
    """Intra-plane links (0-1, 2-3) always up; all other links follow windows."""
    with path.open('w', newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['scenario_id', 'src', 'dst', 't_start_s', 't_end_s', 'available', 'rate_bps', 'prop_delay_ms'])
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                rows = [(0, duration, 1)] if (i, j) in INTRA else inter_windows
                for a, b, up in rows:
                    w.writerow(['t', SATS[i], SATS[j], a, b, up, 1e9 if up else 0, 1])


class ConfigTests(unittest.TestCase):
    def test_kernel_timeout_model(self):
        self.assertAlmostEqual(ac.kernel_tcp_timeout_s(15), 924.6, places=1)
        n = ac.tcp_retries2_for(2700)
        self.assertGreaterEqual(ac.kernel_tcp_timeout_s(n), 2820)
        self.assertLess(ac.kernel_tcp_timeout_s(n - 1), 2820)
        self.assertIsNone(ac.resolve_tcp_retries2('keep', 2700))
        with self.assertRaises(ValueError):
            ac.resolve_tcp_retries2('2', 2700)

    def test_groups_and_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            trace = Path(tmp) / 't.csv'
            write_trace(trace, [(0, 10, 1), (10, 40, 0), (40, 60, 1)], 60)
            self.assertEqual(ac.resolve_groups('auto', trace, SATS, 60), [[0, 1], [2, 3]])
            with self.assertRaises(ValueError):
                ac.resolve_groups('0,2;1,3', trace, SATS, 60)
            self.assertAlmostEqual(ac.max_ring_outage(trace, SATS, 60), 30)
            env = dict(E3_ADAPTIVE_H='1', E3_HIERARCHICAL='1')
            cfg = ac.resolve(env, 'diloco8', 'aware', trace, SATS, 60, 128)
            self.assertEqual(cfg['global_sync_h'], 64)
            self.assertEqual(cfg['hierarchical']['groups'], [[0, 1], [2, 3]])
            self.assertEqual(cfg['adaptive_h']['max_local_steps'], 512)
            # OFF keeps the baseline unless the hierarchical OFF ablation is set.
            self.assertIsNone(ac.resolve(env, 'diloco8', 'off', trace, SATS, 60, 128))
            off = ac.resolve(dict(E3_HIERARCHICAL_IN_OFF='1'), 'diloco8', 'off', trace, SATS, 60, 128)
            self.assertIsNone(off['adaptive_h'])
            self.assertIsNone(ac.resolve(env, 'ddp', 'aware', trace, SATS, 60, 128))
            self.assertIsNone(ac.resolve({}, 'diloco8', 'aware', trace, SATS, 60, 128))
            parsed = ac.from_worker_env(ac.worker_env(cfg))
            self.assertEqual(parsed['groups'], [[0, 1], [2, 3]])
            self.assertTrue(parsed['adaptive'] and parsed['hierarchical'])
            self.assertEqual(ac.from_worker_env(ac.worker_env(None)), None)

    def test_reactive_sync_h_override(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', {'E3_WORKER_SATS': ','.join(SATS)}):
            trace = Path(tmp) / 't.csv'
            write_trace(trace, [(0, 60, 1)], 60)
            s = ReactiveScheduler(trace, time.time(), 60, 0, 'diloco8', tmp, mode='off', sync_h=64)
            try:
                self.assertEqual(s.next_step, 64)
                self.assertEqual(s.stop_interval, 4)  # 32 ops x H8 = 256 steps = 4 x 64
            finally:
                s.close()


class TopologyOffsetTests(unittest.TestCase):
    def test_plane_subcomm_lines_ignored(self):
        import json
        from e3_topology import resolve_topology
        order = [0, 1, 2, 3]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rank in range(4):
                right, left = order[(rank + 1) % 4], order[(rank - 1) % 4]
                glob = ('h:1:1 [0] NCCL INFO Channel 00/01 :    0   1   2   3\n'
                        f'h:1:1 [0] NCCL INFO Channel 00/0 : {rank}[0] -> {right}[0] [send] via NET/Socket/0\n'
                        f'h:1:1 [0] NCCL INFO Channel 00/0 : {left}[0] -> {rank}[0] [receive] via NET/Socket/0\n')
                peer = 1 - (rank % 2)
                sub = ('h:1:1 [0] NCCL INFO Channel 00/02 :    0   1\n'
                       f'h:1:1 [0] NCCL INFO Channel 00/0 : {rank % 2}[0] -> {peer}[0] [send] via NET/Socket/0\n')
                (root / f'nccl_rank{rank}.log').write_text(glob + sub)
                # Without the marker the two-rank lines break strict verification ...
            with self.assertRaises(RuntimeError):
                resolve_topology(root, 'ring_strict', timeout_s=0, verify_connections=True)
            for rank in range(4):
                size = len((root / f'nccl_rank{rank}.log').read_text().split('NCCL INFO Channel 00/02')[0]
                           .rsplit('\n', 1)[0]) + 1
                (root / f'nccl_global_log_offset_rank{rank}.json').write_text(json.dumps(dict(bytes=size)))
            # ... with it, only the four-rank communicator is verified.
            topo = resolve_topology(root, 'ring_strict', timeout_s=0, verify_connections=True)
            self.assertEqual(len(topo['required_edges']), 8)


class AdaptiveGrantTests(unittest.TestCase):
    def test_four_ranks_train_through_outage(self):
        windows = [(0, .5, 1), (.5, 2.0, 0), (2.0, 3.0, 1)]
        h, cap, step_s = 8, 400, .002
        env = {'E3_GRANT_MAX_OPS': '4', 'E3_LOCAL_STEP_BUDGET_S': '.004',
               'E3_OBSERVED_FACTOR': '1.5', 'E3_MIN_TRANSFER_S': '.01',
               'E3_CONTACT_OPEN_GUARD_S': '.01', 'E3_LAUNCH_GUARD_S': '.01',
               'E3_CONTROL_POLL_S': '.002', 'E3_RENDEZVOUS_TIMEOUT': '5',
               'E3_VERIFY_REPLAY': '0', 'E3_ADAPTIVE_H_MIN_DEFER_S': '.05',
               'E3_WORKER_SATS': ','.join(SATS)}
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ', env):
            root = Path(tmp)
            trace = root / 'trace.csv'
            write_trace(trace, windows, 3.0)
            t0 = time.time() + .1
            logs = [[] for _ in range(4)]
            errors = []

            def worker(rank):
                s = BatchScheduler(trace, t0, 3.0, rank, 'diloco8', root, mode='aware',
                                   margin=.02, factor=1, run_id='adaptive-test')
                try:
                    while time.time() < t0:
                        time.sleep(.001)
                    step = last = local_until = 0
                    block = time.perf_counter()
                    while True:
                        time.sleep(step_s)
                        step += 1
                        if step % h or step < local_until:
                            continue
                        s.observe_compute((time.perf_counter() - block) * h / max(1, step - last if not local_until else h))
                        block = time.perf_counter()
                        ok, opid = s.gate('collective', step, 1024, remaining_ops=10 ** 6,
                                          tag='outer', local_budget_steps=cap - (step - last))
                        now = time.time() - t0
                        if ok == 'local':
                            local_until = step + s.last_local['steps']
                            logs[rank].append(('local', step, s.last_local['steps'], now))
                            continue
                        if not ok:
                            logs[rank].append(('stop', step, 0, now))
                            break
                        logs[rank].append(('sync', step, step - last, now))
                        s.complete(opid, step, 1024)
                        s.observe_sync(.001)
                        s.finish_operation(opid, step)
                        last = step
                except Exception as exc:
                    errors.append(repr(exc))
                finally:
                    s.close()

            threads = [threading.Thread(target=worker, args=(r,), daemon=True) for r in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(15)
            self.assertFalse(any(t.is_alive() for t in threads))
            self.assertEqual(errors, [])
            kinds = [[(k, st, n) for k, st, n, _ in log] for log in logs]
            self.assertTrue(all(k == kinds[0] for k in kinds), 'ranks disagreed on decisions')
            self.assertTrue(any(k == 'local' for k, *_ in kinds[0]), 'no train-through-outage decision')
            for k, step, n, when in logs[0]:
                if k == 'sync':
                    # Grants only inside contact windows, never beyond the cap.
                    self.assertTrue(any(up and a <= when < b for a, b, up in windows), (step, when))
                    self.assertLessEqual(n, cap)
                if k == 'local':
                    self.assertLess(when, 2.0)  # decided when the next sync cannot fit
                    self.assertEqual(n % h, 0)
            batches = list(csv.DictReader((root / 'e3_batch_rank0.csv').open()))
            self.assertTrue(any(r['status'] == 'defer_local' for r in batches))


if __name__ == '__main__':
    unittest.main()
