"""Reservation SSH policy tests; no actual SSH connections."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import remote

class ReservationSSHTests(unittest.TestCase):
    def test_scoped_keys_and_modes(self):
        nodes=[f'graffiti-{i}.nancy.grid5000.fr' for i in range(1,5)]
        with tempfile.TemporaryDirectory() as tmp, patch.object(remote,'hosts',return_value=nodes), patch.object(Path,'home',return_value=Path(tmp)), patch.dict(os.environ,{'OAR_JOB_ID':'123'}):
            key=remote.reservation_known_hosts()
            self.assertTrue(key.is_file())
            self.assertIn('nancy-123-',key.name)
            self.assertIn('StrictHostKeyChecking=yes',remote.ssh_options(nodes[0]))
            self.assertIn('StrictHostKeyChecking=accept-new',remote.ssh_options(nodes[0],enroll=True))
            with self.assertRaises(RuntimeError):
                remote.ssh_options('other.nancy.grid5000.fr')
            with patch.dict(os.environ,{'OAR_JOB_ID':'124'}):
                self.assertNotEqual(key,remote.reservation_known_hosts())
            with patch.object(remote,'run') as run:
                remote.refresh_deployed_keys(nodes)
                self.assertEqual(run.call_count,8)
                for call in run.call_args_list:
                    self.assertEqual(call.args[0][:3],['ssh-keygen','-f',str(key)])
            with patch.object(remote,'run') as run:
                remote.refresh_deployed_keys(nodes[:2])
                self.assertEqual(run.call_count,4)
            with self.assertRaises(RuntimeError):
                remote.refresh_deployed_keys(['outside.nancy.grid5000.fr'])

if __name__=='__main__':unittest.main()
