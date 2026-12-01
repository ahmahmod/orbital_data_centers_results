import csv
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('gloo_schedule_test',ROOT/'gossip'/'schedule.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class GlooAdaptiveTests(unittest.TestCase):
    def test_reverse_contact_and_observations(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{
            'E3_GLOO_POLICY':'adaptive_v1','E3_GLOO_MARGIN_S':'1',
            'E3_GLOO_OPEN_GUARD_S':'0','E3_GLOO_MIN_TRANSFER_S':'.05'}):
            root=Path(tmp);trace=root/'trace.csv'
            with trace.open('w') as f:
                w=csv.writer(f)
                w.writerow(['src','dst','t_start_s','t_end_s','available','rate_bps','prop_delay_ms'])
                for i in range(4):
                    for j in range(4):
                        if i==j:continue
                        for a,b,up in ([(0,10,0),(10,60,1)] if (i,j)==(1,0) else [(0,60,1)]):
                            w.writerow([f'SAT-DEMO-{i+1:03d}',f'SAT-DEMO-{j+1:03d}',a,b,up,1e9,1])
            s=module.ContactScheduler(trace,100,60,0,'gossip8',root,mode='aware')
            try:
                slot=s.next_slot(1,1000,101)
                self.assertEqual(slot[0],110)
                w=slot[2]
                s.samples.append(dict(peer=1,bytes=1000,rates=w[2:4],delay=sum(w[4:6]),stamp=110,elapsed=2))
                self.assertEqual(s.estimate_peer(1,1000,w,111)[0],3)
                self.assertEqual(s.estimate_peer(1,1000,w,300)[3],0)
                self.assertIsNone(s.next_slot(1,1000,159.5))
            finally:s.close()
if __name__=='__main__':unittest.main()
