"""Mocked deployment evidence and local subprocess tests."""
import sys
import os
import json
from contextlib import ExitStack
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, call
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import deployment as d

class DeploymentTests(unittest.TestCase):
    def test_terminal_failure(self):
        log='Deployment #D-123 done\nThe deployment failed on nodes:\ngraffiti-3 (Timeout)\n'
        self.assertTrue(d.confirmed_failure(log,1))
        self.assertFalse(d.confirmed_failure(log,None))
        self.assertFalse(d.confirmed_failure('Timeout in BroadcastEnvKascade',1))

    def test_partial_evidence(self):
        nodes=['graffiti-1.nancy.grid5000.fr','graffiti-2.nancy.grid5000.fr']
        log='The deployment succeeded on nodes:\n  graffiti-1\nThe deployment failed on nodes:\n  graffiti-2 (Timeout)\n'
        self.assertEqual(d.failed_subset(log,nodes),nodes[1:])
        self.assertIsNone(d.failed_subset('The deployment failed on nodes:\n  graffiti-2',nodes))

    def test_gpu_failure_preserves_boot(self):
        with patch.object(d,'ssh',side_effect=['12345678-1234-1234-1234-123456789abc\ndebian:13',RuntimeError('nvidia-smi: command not found'),'available']):
            result=d.probe('node')
        self.assertTrue(result['ssh_ok'])
        self.assertIn('boot',result)
        self.assertEqual(result['os'],'debian:13')
        self.assertFalse(result['gpu_ok'])
        self.assertTrue(result['shared_ok'])
        self.assertFalse(d.ready({'node':result},'debian13-big'))

    def test_ssh_failure(self):
        with patch.object(d,'ssh',side_effect=RuntimeError('Host key verification failed')):
            result=d.probe('node')
        self.assertFalse(result['ssh_ok'])
        self.assertEqual(d.failure_kind(result['error']),'ssh_host_key')
        self.assertFalse(d.ready({'node':result},'debian13-big'))

    def test_readiness_and_boot(self):
        v={'boot':'abc','os':'debian:13','gpu_ok':True,'shared_ok':True}
        self.assertTrue(d.ready({'node':v},'debian13-big'))
        self.assertFalse(d.ready({'node':v},'debian12-big'))
        self.assertTrue(d.same_boot({'node':v},{'node':v}))
        self.assertFalse(d.same_boot({'node':v},{'node':{}}))

    def test_live_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc,log=d.run_deployment([sys.executable,'-c','print("deployment output")'],Path(tmp)/'log',5,False)
            self.assertEqual(rc,0)
            self.assertIn('deployment output',log)

    def test_ambiguous_timeout(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc,log=d.run_deployment([sys.executable,'-c','import time; time.sleep(10)'],Path(tmp)/'log',.1,False)
            self.assertIsNone(rc)
            self.assertFalse(d.confirmed_failure(log,rc))

    def test_silence_is_diagnostic_not_restart(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,{'E2_DEPLOY_SILENCE_S':'1','E2_DEPLOY_STATUS_ON_SILENCE':'1'}), patch.object(d,'server_status',return_value=(False,'mock server timeout')) as status:
            path=Path(tmp)/'log'
            rc,log=d.run_deployment([sys.executable,'-c','import time; time.sleep(2); print("done")'],path,8,False)
            self.assertEqual(rc,0)
            self.assertIn('done',log)
            self.assertGreaterEqual(status.call_count,1)
            self.assertIn('mock server timeout',path.with_suffix('.diagnostics.log').read_text())
            self.assertNotIn('mock server timeout',log)

    def test_server_preflight_failure(self):
        with patch.object(d,'server_status',return_value=(False,'mock timeout')):
            d.check_server()  # status failure is diagnostic only

class RecoveryFlowTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack()
        self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.nodes=[f'graffiti-{i}.nancy.grid5000.fr' for i in range(1,5)]
        self.stack.enter_context(patch.object(d,'ROOT',self.root))
        self.stack.enter_context(patch.object(d,'hosts',return_value=self.nodes))
        self.stack.enter_context(patch.object(d,'guard_idle'))
        self.renew=self.stack.enter_context(patch.object(d,'refresh_deployed_keys'))
        self.stack.enter_context(patch.object(d.time,'sleep'))
        self.stack.enter_context(patch.dict(os.environ,{
            'OAR_JOB_ID':'123','E2_DEPLOY_MAX_ATTEMPTS':'2',
            'E2_DEPLOY_RECOVERY_S':'0','E2_GPU_READY_TIMEOUT_S':'0',
            'E2_DEPLOY_RETRY_DELAY_S':'0','E2_DEPLOY_RETRY_FAILED_ONLY':'1','E2_DEPLOY_SERVER_PREFLIGHT':'0'}))
        self.state=self.root/'setup_logs/deployment_123.json'
        self.nodefile=self.root/'nodes'
        self.nodefile.write_text('\n'.join(self.nodes)+'\n')
        self.stack.enter_context(patch.dict(os.environ,{'OAR_NODE_FILE':str(self.nodefile),'E2_DEPLOY_INSTALL_KEY':'0','E2_DEPLOY_VERBOSE_LEVEL':''}))

    def snapshot(self,boot,healthy=True):
        return {n:dict(boot=boot+str(i),os='debian:13',ssh_ok=True,
                       gpu_ok=healthy,shared_ok=True,errors={}) for i,n in enumerate(self.nodes)}

    def seed_state(self,**fields):
        self.state.parent.mkdir(exist_ok=True)
        self.state.write_text(json.dumps(dict(d.identity('debian13-big',self.nodes),**fields)))

    def test_plain_command(self):
        self.assertEqual(d.deployment_command('debian13-big',self.nodefile),['kadeploy3','-f',str(self.nodefile),'-e','debian13-big'])

    def test_success_and_reuse(self):
        before,after=self.snapshot('old'),self.snapshot('new')
        with patch.object(d,'probes',side_effect=[after,after]) as probes,patch.object(d,'run_deployment',return_value=(0,'success')) as run:
            self.assertEqual(d.deploy('debian13-big',self.nodes),after)
            self.assertEqual(d.deploy('debian13-big',self.nodes),after)
            self.assertEqual(run.call_count,1)
            self.assertEqual(probes.call_count,2)
            self.assertEqual(run.call_args.args[0],['kadeploy3','-f',str(self.nodefile),'-e','debian13-big'])
        self.assertEqual(json.loads(self.state.read_text())['status'],'verified')

    def test_delayed_gpu_readiness(self):
        before,waiting,after=self.snapshot('old'),self.snapshot('new',False),self.snapshot('new')
        with patch.object(d,'probes',side_effect=[waiting,after,after]),patch.object(d,'run_deployment',return_value=(0,'success')) as run:
            self.assertEqual(d.deploy('debian13-big',self.nodes),after)
            self.assertEqual(run.call_count,1)

    def test_partial_retry(self):
        before,after=self.snapshot('old'),self.snapshot('new')
        intermediate=self.snapshot('new')
        intermediate[self.nodes[-1]]=dict(before[self.nodes[-1]],gpu_ok=False)
        log='Deployment #D-123 done\nThe deployment succeeded on nodes:\n'
        log+=''.join('  '+n+'\n' for n in self.nodes[:-1])
        log+='The deployment failed on nodes:\n  '+self.nodes[-1]+' (Timeout)\n'
        targets=[]
        def execute(cmd,*args):
            targets.append(Path(cmd[cmd.index('-f')+1]).read_text().splitlines())
            return (1,log) if len(targets)==1 else (0,'success')
        with patch.object(d,'probes',side_effect=[intermediate,after]),patch.object(d,'run_deployment',side_effect=execute):
            self.assertEqual(d.deploy('debian13-big',self.nodes),after)
        self.assertEqual(targets,[self.nodes,self.nodes[-1:]])
        self.assertEqual(self.renew.call_args_list,[call(self.nodes),call(self.nodes[-1:])])

    def test_ambiguous_request_never_retried(self):
        before=self.snapshot('old')
        with patch.object(d,'probes',return_value=before),patch.object(d,'run_deployment',return_value=(None,'timeout')) as run:
            with self.assertRaises(RuntimeError):d.deploy('debian13-big',self.nodes)
            with self.assertRaises(RuntimeError):d.deploy('debian13-big',self.nodes)
            self.assertEqual(run.call_count,1)
        self.renew.assert_not_called()
        self.assertEqual(json.loads(self.state.read_text())['status'],'pending')

    def test_pending_success_not_redeployed_even_with_retry(self):
        after=self.snapshot('new')
        self.seed_state(status='pending',server_success=True,before=self.snapshot('old'))
        with patch.object(d,'probes',return_value=after),patch.object(d,'run_deployment') as run:
            self.assertEqual(d.deploy('debian13-big',self.nodes,retry=True),after)
            run.assert_not_called()

if __name__=='__main__':unittest.main()
