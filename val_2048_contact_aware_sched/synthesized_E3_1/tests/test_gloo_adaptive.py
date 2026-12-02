"""CPU-only admission and measurement tests for native Gloo."""
import csv
import importlib.util
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('gloo_schedule_test',ROOT/'gossip'/'schedule.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def make_trace(path,duration=60,reverse_outage=10):
    with path.open('w') as f:
        w=csv.writer(f)
        w.writerow(['src','dst','t_start_s','t_end_s','available','rate_bps','prop_delay_ms'])
        for i in range(4):
            for j in range(4):
                if i==j:continue
                intervals=[(0,reverse_outage,0),(reverse_outage,duration,1)] if (i,j)==(1,0) and reverse_outage else [(0,duration,1)]
                for a,b,up in intervals:
                    w.writerow([f'SAT-DEMO-{i+1:03d}',f'SAT-DEMO-{j+1:03d}',a,b,up,1e9,1])


class GlooAdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.env=patch.dict(os.environ,{'E3_GLOO_POLICY':'adaptive_v1','E3_GLOO_MARGIN_S':'1',
            'E3_GLOO_OPEN_GUARD_S':'0','E3_GLOO_MIN_TRANSFER_S':'.05','E3_GLOO_OBSERVED_FACTOR':'1.5',
            'E3_GLOO_OBSERVED_MAX_AGE_S':'120','E3_GLOO_QUEUE_POLICY':'latest'})
        self.env.start()
    def tearDown(self):self.env.stop();self.tmp.cleanup()

    def test_reverse_contact_and_observations(self):
        trace=self.root/'trace.csv';make_trace(trace)
        s=module.ContactScheduler(trace,100,60,0,'gossip8',self.root,mode='aware')
        try:
            slot=s.next_slot(1,1000,101)
            self.assertEqual(slot[0],110)
            w=slot[2]
            s.samples.append(dict(peer=1,bytes=1000,rates=w[2:4],delay=sum(w[4:6]),stamp=110,elapsed=2))
            self.assertEqual(s.estimate_peer(1,1000,w,111)[0],3)
            self.assertEqual(s.estimate_peer(1,1000,w,300)[3],0)
            self.assertIsNone(s.next_slot(1,1000,159.5))
        finally:s.close()

    def test_actual_admission_and_fresh_version(self):
        trace=self.root/'trace.csv';make_trace(trace,reverse_outage=0)
        s=module.ContactScheduler(trace,time.time()-1,60,0,'gossip64',self.root,mode='aware')
        try:
            ok,cid=s.gate('peer',64,1024,peer=1,version=64,created_unix=time.time())
            self.assertTrue(ok)
            self.assertTrue(s.begin_send(cid,128,time.time()))
            s.observe_send(cid,.1);s.complete(cid,128,bytes_=1024,peer=1,version=128)
            self.assertEqual(len(s.samples),1)
            self.assertEqual(len(s.pending),0)
            with (self.root/'e3_scheduler_decisions_rank0.csv').open() as fp:rows=list(csv.DictReader(fp))
            launched=next(r for r in rows if r['scheduler_action']=='start')
            self.assertEqual(launched['sender_model_version'],'128')
            self.assertEqual(launched['selected_H'],'64')
        finally:s.close()

    def test_off_does_not_wait(self):
        trace=self.root/'trace.csv';make_trace(trace)
        s=module.ContactScheduler(trace,time.time(),60,0,'gossip8',self.root,mode='off')
        try:
            start=time.monotonic();ok,cid=s.gate('peer',8,1024,peer=1,version=8)
            self.assertTrue(ok);self.assertLess(time.monotonic()-start,.5)
            self.assertTrue(s.latest);self.assertFalse(s.adaptive)
            self.assertTrue(s.begin_send(cid,8,time.time()))
            s.observe_send(cid,.1);self.assertFalse(s.samples)
        finally:s.close()

    def test_legacy_queue(self):
        trace=self.root/'trace.csv';make_trace(trace)
        with patch.dict(os.environ,{'E3_GLOO_POLICY':'legacy'}):
            s=module.ContactScheduler(trace,time.time(),60,0,'gossip8',self.root,mode='off')
            try:self.assertFalse(s.latest);self.assertFalse(s.adaptive)
            finally:s.close()

if __name__=='__main__':unittest.main()
