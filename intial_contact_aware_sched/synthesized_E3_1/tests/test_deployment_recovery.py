"""CPU-only regression tests for deployment failure classification."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from deployment import confirmed_failure, failure_kind, ready

class DeploymentTests(unittest.TestCase):
    def test_terminal_failure(self):
        log='Deployment #D-123f1c38-8b21-4066-ba12-6e84a79af28b done\nThe deployment failed on nodes\ngraffiti-3 (BroadcastEnvKascade-send_environment: Timeout)\n'
        self.assertTrue(confirmed_failure(log,1))
        self.assertTrue(confirmed_failure(log,0))
        self.assertFalse(confirmed_failure(log,None))
        self.assertFalse(confirmed_failure('Timeout in BroadcastEnvKascade',1))
        self.assertFalse(confirmed_failure('Deployment #D-123 done',1))
    def test_probe_classification(self):
        self.assertEqual(failure_kind('REMOTE HOST IDENTIFICATION HAS CHANGED'),'ssh_host_key')
        self.assertEqual(failure_kind('nvidia-smi: command not found'),'gpu_runtime')
        self.assertEqual(failure_kind('Connection timed out'),'timeout')
        self.assertFalse(ready({},'debian13-big'))

if __name__=='__main__':unittest.main()
