import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from extended.common import RunEvidence, exclusive_run


ROOT = Path(__file__).resolve().parents[2]/'scripts'/'phase_a_c'
SCRIPT = ROOT/'runners'/'run_followup_campaign.py'
spec = importlib.util.spec_from_file_location('run_followup_campaign', SCRIPT)
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


class OperatorPauseTests(unittest.TestCase):
    def test_supervisor_pause_and_status_controls_need_no_training_arguments(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            supervisor.control(root, 'pause')
            self.assertTrue((root/'operator.pause').exists())
            output=StringIO()
            with redirect_stdout(output):
                supervisor.control(root, 'status')
            self.assertTrue(json.loads(output.getvalue())['pause_requested'])

    def test_pause_and_status_cli_need_only_output_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            paused=subprocess.run([sys.executable, str(SCRIPT), '--control', 'pause', '--output-dir', folder],
                                  capture_output=True, text=True, check=True)
            self.assertIn('Pause requested', paused.stdout)
            self.assertTrue((Path(folder)/'operator.pause').exists())
            status=subprocess.run([sys.executable, str(SCRIPT), '--control', 'status', '--output-dir', folder],
                                  capture_output=True, text=True, check=True)
            self.assertTrue(json.loads(status.stdout)['pause_requested'])

    def test_rejected_duplicate_resume_does_not_clear_pause_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            marker=root/'operator.pause'; marker.write_text('pause')
            with exclusive_run(root):
                with self.assertRaises(OSError):
                    supervisor.supervise(root, root/'cache', root/'registry.json', resume_paused=True)
            self.assertTrue(marker.exists())

    def test_supervisor_stops_after_user_pause_without_restarting_child(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            child = type('Child', (), {'pid': 123, 'wait': lambda self: 76})()
            with patch.object(supervisor, 'ROOT', root), patch.object(supervisor.subprocess, 'Popen', return_value=child) as popen:
                supervisor.supervise(root, root/'cache', root/'registry.json')
            self.assertEqual(popen.call_count, 1)
            status = json.loads((root/'status.json').read_text())
            self.assertEqual(status['state'], 'PAUSED_BY_USER')
            self.assertEqual(status['worker_exit_code'], 76)

    def test_forced_exit_between_atomic_commits_resumes_same_trajectory(self):
        script = r'''import sys, time
from pathlib import Path
from extended.common import RunEvidence, exclusive_run
folder=Path(sys.argv[1]); resume=sys.argv[2]=='resume'; interrupt=sys.argv[3]=='interrupt'
with exclusive_run(folder):
    store=RunEvidence(folder, {'protocol':'synthetic'}, ['trajectory'], resume=resume)
    records=store.evaluations()
    for i in range(len(records), 4):
        store.write(f'evaluation_{i:06d}', {'coordinate':i, 'score':i*i})
        if i==0 and interrupt and not resume:
            Path(sys.argv[4]).write_text('committed')
            time.sleep(60)
'''
        with tempfile.TemporaryDirectory() as temp:
            partial = Path(temp)/'partial'
            env = dict(__import__('os').environ, PYTHONPATH=str(ROOT))
            ready=Path(temp)/'ready'
            first = subprocess.Popen([sys.executable, '-c', script, str(partial), 'fresh', 'interrupt', str(ready)], env=env)
            try:
                deadline=time.monotonic()+10
                while not ready.exists() and first.poll() is None and time.monotonic()<deadline:
                    time.sleep(.02)
                self.assertTrue(ready.exists(), 'synthetic child did not reach its committed checkpoint')
                committed=(partial/'evaluation_000000.json').read_bytes()
                first.kill(); first.wait(timeout=5)
            finally:
                if first.poll() is None:
                    first.kill()
                first.wait(timeout=5)
            subprocess.run([sys.executable, '-c', script, str(partial), 'resume', 'complete', str(ready)], env=env, check=True)
            self.assertEqual((partial/'evaluation_000000.json').read_bytes(), committed)
            complete = Path(temp)/'complete'
            subprocess.run([sys.executable, '-c', script, str(complete), 'fresh', 'complete', str(ready)], env=env, check=True)
            self.assertEqual(RunEvidence(partial, {'protocol':'synthetic'}, ['trajectory'], resume=True).evaluations(),
                             RunEvidence(complete, {'protocol':'synthetic'}, ['trajectory'], resume=True).evaluations())


if __name__ == '__main__':
    unittest.main()
