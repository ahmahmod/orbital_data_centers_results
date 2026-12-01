"""CPU tests for split DiLoCo estimation without GPUs."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from e3_batch_control import BatchScheduler
from test_nccl_topology_broker import make_trace

class AdaptiveEstimatorTests(unittest.TestCase):
    def test_compute_survives_contact_change_and_validation_cap(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict('os.environ',{
            'E3_NCCL_ESTIMATOR':'adaptive_v1','E3_COMPUTE_FACTOR':'1.5',
            'E3_LOCAL_STEP_BUDGET_S':'.25','E3_OBSERVED_FACTOR':'1.5',
            'E3_GRANT_MAX_OPS':'32','E3_OBSERVED_MAX_AGE_S':'120'}):
            root=Path(tmp);trace=root/'trace.csv';make_trace(trace,300)
            now=time.time()
            s=BatchScheduler(trace,now,300,0,'diloco64',root,mode='aware',margin=15,run_id='split')
            try:
                empty=[dict(samples=[]) for _ in range(4)]
                self.assertEqual(s._plan(now+1,1024,32,empty)['K'],2)
                rows=[dict(samples=[],compute_samples=[1.0],sync_samples=[
                    dict(stamp=now,rate=1e9,delay=.001,elapsed=.1,full=False)]) for _ in range(4)]
                plan=s._plan(now+1,1024,32,rows)
                self.assertTrue(plan['compute_calibrated'])
                self.assertTrue(plan['sync_calibrated'])
                self.assertGreater(plan['K'],2)
                self.assertLess(plan['estimate'],16.5)
                self.assertEqual(s._plan(now+1,1024,2,rows)['K'],2)
                aged=s._plan(now+130,1024,32,rows)
                self.assertTrue(aged['compute_calibrated'])
                self.assertFalse(aged['sync_calibrated'])
                self.assertEqual(aged['K'],2)
            finally:s.close()

if __name__=='__main__':unittest.main()
