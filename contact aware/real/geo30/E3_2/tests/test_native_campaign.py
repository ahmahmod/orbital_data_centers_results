"""CPU-only campaign planning, identity and resume tests."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import campaign
from native_config import FAMILIES


def trace_file(root, duration=10800):
    p=Path(root)/'trace.csv'
    with p.open('w') as f:
        w=csv.writer(f)
        w.writerow(['src','dst','t_start_s','t_end_s','available','rate_bps','prop_delay_ms'])
        for i in range(4):
            for j in range(4):
                if i!=j:w.writerow([f'SAT-DEMO-{i+1:03d}',f'SAT-DEMO-{j+1:03d}',0,duration,1,1e9,1])
    return p


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.env={'AUTO_TRACE':str(trace_file(self.root))}

    def tearDown(self):self.tmp.cleanup()

    def test_default_matrix(self):
        for family,count in [('ddp',2),('diloco',4),('gossip',4)]:
            with self.subTest(family=family):
                env,methods,modes,trace,sha=campaign.configuration(family,self.env)
                self.assertEqual(len(methods)*len(modes),count)
                self.assertEqual(tuple(methods),FAMILIES[family])
                self.assertEqual(env['E3_GRANT_MAX_OPS'],'16')
                self.assertEqual(env['E3_EVAL_STEPS'],'0' if family=='gossip' else '1024' if family=='diloco' else '128')
                self.assertEqual(modes,['off','aware'])

    def test_filters_and_invalid_transport(self):
        env,methods,modes,_,_=campaign.configuration('diloco',dict(self.env,AUTO_METHODS='diloco64',AUTO_MODES='aware',E3_GRANT_MAX_OPS='4'))
        self.assertEqual((methods,modes,env['E3_GRANT_MAX_OPS']),(['diloco64'],['aware'],'4'))
        with self.assertRaises(ValueError):campaign.configuration('diloco',dict(self.env,AUTO_TRANSPORTS='ring'))
        with self.assertRaises(ValueError):campaign.configuration('gossip',dict(self.env,E3_GLOO_MARGIN_S='-1'))
        with self.assertRaises(ValueError):campaign.configuration('diloco',dict(self.env,E3_EVAL_STEPS='129'))
        with self.assertRaises(ValueError):campaign.configuration('diloco',dict(self.env,E3_GRANT_MAX_OPS='0'))

    def test_resume_and_changed_configuration(self):
        env,_,_,_,sha=campaign.configuration('diloco',self.env)
        wanted=campaign.expected_config('diloco64','aware',env,sha)
        label=campaign.case_label('diloco64','aware',env,wanted)
        d=self.root/f'E3_1_diloco64_aware_{label}_sample';d.mkdir()
        self.assertIn('incomplete',campaign.existing(self.root,'diloco64','aware',env,wanted))
        env['AUTO_RETRY_FAILED']='1'
        self.assertIsNone(campaign.existing(self.root,'diloco64','aware',env,wanted))
        (d/'e2_run_config.json').write_text(json.dumps(wanted))
        (d/'execution_status.json').write_text('{"success":true}')
        (d/'e3_summary.json').write_text('{"run_success":true}')
        self.assertIn('success',campaign.existing(self.root,'diloco64','aware',env,wanted))
        env['E3_GRANT_MAX_OPS']='8'
        changed=campaign.expected_config('diloco64','aware',env,sha)
        self.assertIsNone(campaign.existing(self.root,'diloco64','aware',env,changed))
        self.assertFalse(campaign.same(False,0))

    def test_native_gloo_metadata(self):
        env,_,_,_,sha=campaign.configuration('gossip',self.env)
        off=campaign.expected_config('gossip8','off',env,sha)
        aware=campaign.expected_config('gossip8','aware',env,sha)
        self.assertEqual(off['gloo_config'],aware['gloo_config'])
        self.assertEqual(aware['sync_transport'],'native_gloo')
        self.assertNotIn('nccl_grant_config',aware)
        self.assertIsNone(aware['eval_steps'])

    def test_custom_gossip_training(self):
        env,_,_,_,sha=campaign.configuration('gossip',dict(self.env,MAX_EPOCHS='200',E3_EVAL_STEPS='128'))
        cfg=campaign.expected_config('gossip8','aware',env,sha)
        self.assertEqual(cfg['max_epochs'],200)
        self.assertEqual(cfg['lr_schedule'],'warmup5_cosine200')
        self.assertEqual(cfg['eval_steps'],128)
        self.assertEqual(cfg['validation_schedule'],'every_step_checkpoint')
        env,_,_,_,sha=campaign.configuration('gossip',dict(self.env,MAX_EPOCHS='200',LR_SCHEDULE_EPOCHS='100'))
        cfg=campaign.expected_config('gossip8','aware',env,sha)
        self.assertEqual(cfg['lr_schedule_epochs'],100)
        self.assertIsNone(cfg['eval_steps'])
        with self.assertRaises(ValueError):campaign.configuration('gossip',dict(self.env,MAX_EPOCHS='200',LR_SCHEDULE_EPOCHS='201'))
        with self.assertRaises(ValueError):campaign.configuration('gossip',dict(self.env,E3_EVAL_STEPS='-1'))

    def test_invalid_trace_horizon(self):
        p=trace_file(self.root,60)
        with self.assertRaises(ValueError):campaign.check_trace(p,120)


if __name__=='__main__':unittest.main()
