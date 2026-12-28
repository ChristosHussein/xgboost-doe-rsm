from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from extended.session import ExecutionSession, SessionBudgetReached, OperatorPauseRequested


class ExecutionSessionTests(unittest.TestCase):
    def test_operator_pause_is_acknowledged_at_checkpoint_and_never_requests_shutdown(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder)/'operator.pause'
            with patch('extended.session.os', SimpleNamespace(name='nt')):
                session = ExecutionSession(10, folder, shutdown=True, pause_file=marker)
            session.activate()
            marker.write_text('pause requested')
            with self.assertRaises(OperatorPauseRequested):
                session.checkpoint()
            with patch('extended.session.subprocess.run') as shutdown:
                session.finish('PAUSED_BY_USER', request_shutdown=False)
                shutdown.assert_not_called()
            self.assertEqual(json.loads(session.path.read_text())['status'], 'PAUSED_BY_USER')
            self.assertTrue(marker.exists())
            self.assertFalse(json.loads(session.path.read_text())['shutdown_requested'])

    def test_explicit_resume_clears_only_operator_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            marker = Path(folder)/'operator.pause'
            marker.write_text('pause requested')
            evidence = Path(folder)/'evaluation_000000.json'
            evidence.write_text('{}')
            ExecutionSession.clear_pause(marker)
            self.assertFalse(marker.exists())
            self.assertTrue(evidence.exists())

    def test_checkpoint_pause_and_persisted_status(self):
        with tempfile.TemporaryDirectory() as folder:
            now = [0.]
            session = ExecutionSession(10, folder, clock=lambda:now[0])
            session.activate()
            now[0] = 35999.
            session.checkpoint()
            now[0] = 36000.
            with self.assertRaises(SessionBudgetReached):
                session.checkpoint()
            session.finish('PAUSED_AT_SAFE_CHECKPOINT')
            status = json.loads(session.path.read_text())
            self.assertEqual(status['elapsed_seconds'], 36000.)
            self.assertFalse(status['shutdown_requested'])

    def test_shutdown_requires_opt_in_and_never_forces_apps(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('extended.session.os', SimpleNamespace(name='nt')):
                session = ExecutionSession(10, folder, shutdown=True)
            with patch('extended.session.subprocess.run') as shutdown:
                session.finish('INACTIVE', request_shutdown=True)
                shutdown.assert_not_called()
                session.activate()
                session.finish('FAILED_OR_INTERRUPTED', request_shutdown=False)
                shutdown.assert_not_called()
                session.finish('PAUSED_AT_SAFE_CHECKPOINT', request_shutdown=True)
                shutdown.assert_called_once_with(['shutdown.exe', '/s', '/t', '0'], check=True)

    def test_session_limit_is_not_an_experiment_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            first = ExecutionSession(10, folder)
            first.activate(); first.finish('PAUSED_AT_SAFE_CHECKPOINT')
            resumed = ExecutionSession(8, folder)
            resumed.activate()
            self.assertNotEqual(first.path, resumed.path)
            self.assertEqual(len(list((Path(folder)/'execution_sessions').glob('*.json'))), 2)


if __name__ == '__main__':
    unittest.main()
