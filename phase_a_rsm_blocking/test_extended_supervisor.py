from pathlib import Path
import importlib.util
import json
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('campaign_supervisor',Path(__file__).parent/'scripts/run_followup_campaign.py')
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


if __name__=='__main__':
    unittest.main()
