#!/usr/bin/env python3
"""CPU-only regression tests for DDP/DiLoCo adaptive K planning."""
import unittest
from collections import deque
from e3_batch_control import BatchScheduler

NOW = 1001.0
RATE = 1e9
DELAY = .01

def scheduler(h=1, estimator='adaptive_v1'):
    s = BatchScheduler.__new__(BatchScheduler)
    s.h, s.estimator = h, estimator
    s.start, s.end = 1000., 1100.
    s.margin, s.open_guard, s.launch_guard = 1., 0., 0.
    s.max_ops, s.local_step_budget = 32, .25
    s.sample_age, s.quantile = 120., .9
    s.compute_factor, s.observed_factor = 1.5, 1.5
    s.required = lambda scope: []
    s.windows = lambda edges: [(0., 30., RATE, 0., DELAY)]
    s.estimate = lambda bytes_, window, scope: .5
    s.compute_samples, s.sync_samples = deque(maxlen=32), deque(maxlen=32)
    s.batch = dict(result=dict(rate=RATE, delay=DELAY))
    return s

def observations(compute=.8, sync=.8, full=None, rate=RATE, stamp=NOW):
    return [dict(compute_samples=[compute], sync_samples=[dict(
        elapsed=sync, rate=rate, delay=DELAY, stamp=stamp, full=False)],
        samples=[] if full is None else [dict(elapsed=full, rate=rate,
            delay=DELAY, stamp=stamp, full=True)]) for _ in range(4)]

class AdaptiveK(unittest.TestCase):
    def plan(self, s, rows, limit=32):
        return s._plan(NOW, 4096, limit, rows)

    def test_ddp_uses_measured_compute_and_backward(self):
        s = scheduler()
        p = self.plan(s, observations())
        self.assertTrue(p['compute_calibrated'] and p['sync_calibrated'])
        self.assertAlmostEqual(p['compute_estimate_s'], 1.2)
        self.assertAlmostEqual(p['sync_estimate_s'], 1.2)
        self.assertAlmostEqual(p['estimate'], 2.4)
        self.assertEqual(p['first_estimate'], p['estimate'])
        self.assertEqual(p['K'], 11)
        self.assertLess(self.plan(s, observations(sync=2.))['K'], p['K'])
        self.assertEqual(self.plan(s, observations(), limit=3)['K'], 3)
        s.max_ops = 2
        self.assertEqual(self.plan(s, observations())['K'], 2)

    def test_calibration_requires_all_workers_and_matching_regime(self):
        s = scheduler()
        r = observations()
        r[3]['sync_samples'] = []
        p = self.plan(s, r)
        self.assertFalse(p['sync_calibrated'])
        self.assertEqual(p['K'], 1)
        for r in (observations(rate=2*RATE), observations(stamp=NOW-121)):
            self.assertEqual(self.plan(s, r)['K'], 1)

    def test_observed_step_is_safety_bound(self):
        s = scheduler()
        p = self.plan(s, observations(full=4.))
        self.assertAlmostEqual(p['estimate'], 6.)
        self.assertEqual(p['K'], 4)

    def test_diloco_first_operation_only_needs_sync(self):
        p = self.plan(scheduler(h=8), observations())
        self.assertAlmostEqual(p['estimate'], 2.4)
        self.assertAlmostEqual(p['first_estimate'], 1.2)
        self.assertEqual(p['K'], 12)

    def test_legacy_ddp_keeps_fixed_compute_floor(self):
        p = self.plan(scheduler(estimator='legacy'), observations(full=1.))
        self.assertAlmostEqual(p['compute_estimate_s'], .25)
        self.assertAlmostEqual(p['estimate'], 1.5)
        self.assertFalse(p['compute_calibrated'])

    def test_no_contact_or_remaining_operations(self):
        s = scheduler()
        self.assertIsNone(self.plan(s, observations(), limit=0))
        s.windows = lambda edges: [(0., 2., RATE, 0., DELAY)]
        self.assertIsNone(self.plan(s, observations()))

    def test_measurement_recording(self):
        s = scheduler()
        s.observe_compute(.4)
        s.observe_compute(float('nan'))
        s.observe_sync(.8)
        s.observe_sync(-1.)
        self.assertEqual(list(s.compute_samples), [.4])
        self.assertEqual(len(s.sync_samples), 1)
        self.assertEqual(s.sync_samples[0]['elapsed'], .8)
        self.assertEqual(s.sync_samples[0]['rate'], RATE)

if __name__ == '__main__':
    unittest.main()
