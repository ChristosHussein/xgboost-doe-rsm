from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('campaign_supervisor',Path(__file__).resolve().parents[2]/'scripts/phase_a_c/runners/run_followup_campaign.py')
supervisor=importlib.util.module_from_spec(spec);spec.loader.exec_module(supervisor)


class SupervisorTests(unittest.TestCase):
    def test_failed_stage_stops_without_advancing_to_main_or_final(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            class Failed:
                pid=123
                def wait(self):
                    return 1
            with patch.object(supervisor.subprocess,'Popen',return_value=Failed()) as spawn:
                with self.assertRaises(RuntimeError):
                    supervisor.supervise(root,root/'cache',root/'registry.json')
            self.assertEqual(spawn.call_count,1)
            state=json.loads((root/'status.json').read_text())
            self.assertEqual(state['state'],'FAILED_SAFE_STOP')
            self.assertEqual(state['stage'],'engineering_pilot_all')
            self.assertEqual(state['completed_stages'],[])
            self.assertFalse((root/'planning_report.json').exists())

    def test_only_safe_session_pause_is_automatically_resumed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);commands=[];returns=iter([75,2])
            class Process:
                pid=123
                def __init__(self,code):
                    self.code=code
                def wait(self):
                    return self.code
            def spawn(command,**kwargs):
                commands.append(list(command));return Process(next(returns))
            with patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                with self.assertRaises(RuntimeError):
                    supervisor.supervise(root,root/'cache',root/'registry.json')
            self.assertNotIn('--resume',commands[0])
            self.assertEqual(commands[1],commands[0]+['--resume'])
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'FAILED_SAFE_STOP')

    def test_main_stage_honours_frozen_main_design_scope(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);commands=[]
            completed=['engineering_pilot_all','engineering_pilot_assessment','statistical_pilot_search',
                'statistical_pilot_assessment','statistical_pilot_responses','initial20_search',
                'initial20_assessment','initial20_responses','offcentre8_search','offcentre8_assessment',
                'offcentre8_responses']
            (root/'status.json').write_text(json.dumps(dict(completed_stages=completed)))
            (root/'planning_report.json').write_text(json.dumps(dict(
                status='READY_FOR_MAIN',
                recommendation=dict(splits=6,seeds=3,planning_goals_met=False),
                runtime_forecast=dict(overhead_scenario_hours=[26.6,66.8]),
                main_design=dict(datasets=['airfoil','spambase','bank_marketing'],
                    methods=['Planned_CCD','Sequential_CCD_GP','Maximin_LHS','Random_Search','TPE_SingleObj'],
                    timed_fractions=[1.0]))))
            class Process:
                pid=123
                def wait(self):
                    return 0
            def spawn(command,**kwargs):
                commands.append(list(command));return Process()
            with patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                supervisor.supervise(root,root/'cache',root/'registry.json')
            self.assertEqual(len(commands),9)
            self.assertIn('--datasets',commands[0])
            ds_idx=commands[0].index('--datasets')
            self.assertEqual(commands[0][ds_idx+1:ds_idx+4],['airfoil','spambase','bank_marketing'])
            self.assertIn('--methods',commands[0])
            m_idx=commands[0].index('--methods')
            self.assertEqual(commands[0][m_idx+1:m_idx+6],
                ['Planned_CCD','Sequential_CCD_GP','Maximin_LHS','Random_Search','TPE_SingleObj'])
            self.assertIn('--time-fractions',commands[0])
            tf_idx=commands[0].index('--time-fractions')
            self.assertEqual(commands[0][tf_idx+1],'1.0')


if __name__=='__main__':
    unittest.main()
