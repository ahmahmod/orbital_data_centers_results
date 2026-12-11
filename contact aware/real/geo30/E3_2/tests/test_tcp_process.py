"""Regression tests independent of iproute2 byte-counter availability."""
import json, os, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tcp_monitor import Sampler, Monitor, config
from tcp_analyze import analyze

class TestTelemetry(unittest.TestCase):
    def test_failed_sample_has_gap_and_periodic_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            m=Sampler(d,0,os.getpid(),{'127.0.0.1'},0,config())
            raw=f'0 0 127.0.0.1:123 127.0.0.1:456 users:(("python",pid={os.getpid()},fd=1)) bytes_sent:10 bytes_acked:10 sk:1'
            with patch('tcp_monitor.command',side_effect=[raw,TimeoutError(),raw]):
                m.sample();m.sample();m.sample()
            m.persist()
            import csv
            with open(Path(d)/'tcp_monitor/socket_stats_rank0.csv') as f:
                self.assertEqual([int(x['sample']) for x in csv.DictReader(f)],[1,3])
            self.assertFalse(json.loads((Path(d)/'tcp_monitor/monitor_status_rank0.json').read_text())['complete'])
            m.fp.close();m.nf.close()
            import shutil
            shutil.rmtree(m.local)

    def test_partial_rank_analysis(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'tcp_monitor').mkdir()
            (p/'e2_run_config.json').write_text(json.dumps(dict(init_unix_s=1,duration_s=10,nodes=[])))
            (p/'validation_rank0.csv').write_text('unix_time_s\n9\n')
            (p/'tcp_monitor/socket_stats_rank0.csv').write_text('cookie,inode,local,peer,sample,unix_s,bytes_sent,bytes_retrans\n1,,127.0.0.1:1,127.0.0.1:2,1,2,10,0\n1,,127.0.0.1:1,127.0.0.1:2,2,3,20,1\n1,,127.0.0.1:1,127.0.0.1:2,4,5,50,2\n')
            result=analyze(p)
            self.assertEqual(result['totals']['bytes_sent'],10)
            self.assertEqual(result['missing_sample_intervals'],1)
            self.assertEqual(result['missing_ranks'],[1,2,3])
            self.assertFalse(result['monitor_complete'])

    def test_process_exports_on_close(self):
        with tempfile.TemporaryDirectory() as d:
            m=Monitor(d,0,os.getpid(),[],0,config())
            m.start()
            try:
                status=Path(d)/'tcp_monitor/monitor_status_rank0.json'
                deadline=time.monotonic()+10
                while not status.exists() and time.monotonic()<deadline:time.sleep(.1)
                self.assertTrue(status.exists())
            finally:m.close()
            self.assertTrue(json.loads(status.read_text())['finalized'])

if __name__=='__main__':unittest.main()
