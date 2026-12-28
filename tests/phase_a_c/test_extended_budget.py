import json
from pathlib import Path
import sys
import tempfile
import unittest
import importlib.util
from unittest.mock import patch

from extended.budget import ActiveTimeBudget, BudgetExhausted
from extended.session import ExecutionSession, GlobalBudgetStopRequested

PACKAGE_ROOT = Path(__file__).resolve().parents[2]/'scripts'/'phase_a_c'
SUPERVISOR_PATH = PACKAGE_ROOT/'runners'/'run_followup_campaign.py'
spec = importlib.util.spec_from_file_location('budget_supervisor', SUPERVISOR_PATH)
supervisor = importlib.util.module_from_spec(spec); spec.loader.exec_module(supervisor)
RUNNER_PATH = PACKAGE_ROOT/'runners'/'run_extended_regression_study.py'
runner_spec = importlib.util.spec_from_file_location('budget_study_runner', RUNNER_PATH)
runner = importlib.util.module_from_spec(runner_spec); runner_spec.loader.exec_module(runner)


class FakeClock:
    def __init__(self, value=0.):
        self.value = value

    def __call__(self):
        return self.value


class ActiveTimeBudgetTests(unittest.TestCase):
    def test_accumulates_sessions_but_excludes_offline_gap(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock()
            first = ActiveTimeBudget(folder, 2, clock=clock)
            first.start(); clock.value = 30; first.checkpoint(); first.close('PAUSED')
            clock.value = 100000
            resumed = ActiveTimeBudget(folder, None, clock=clock)
            resumed.start(); clock.value += 45; resumed.checkpoint()
            self.assertEqual(resumed.elapsed_seconds, 75)
            self.assertEqual(resumed.max_active_hours, 2)
            resumed.close('PAUSED')

    def test_rejects_changed_or_invalid_persisted_limit_and_time(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock()
            budget = ActiveTimeBudget(folder, 2, clock=clock); budget.start(); budget.close('PAUSED')
            with self.assertRaises(ValueError):
                ActiveTimeBudget(folder, 3, clock=clock).start()
            path = Path(folder)/'active_time_budget.json'
            state = json.loads(path.read_text()); state['active_seconds'] = float('nan')
            path.write_text(json.dumps(state))
            with self.assertRaises(ValueError):
                ActiveTimeBudget(folder, None, clock=clock).start()

    def test_rejects_invalid_configured_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            for limit in [True, False, 0, -1, float('nan'), float('inf'), '2']:
                with self.subTest(limit=limit), self.assertRaises(ValueError):
                    ActiveTimeBudget(folder, limit)

    def test_rejects_null_boolean_or_negative_persisted_limits(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'active_time_budget.json'
            for invalid in [None, True, -1]:
                path.write_text(json.dumps(dict(version=1,active_seconds=0,max_active_hours=invalid,
                    status='PAUSED',uncertain_interrupted_sessions=0)))
                with self.subTest(limit=invalid), self.assertRaises(ValueError):
                    ActiveTimeBudget(folder,None).start()

    def test_rejects_ledger_usage_below_last_supervisor_status(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            clock=FakeClock()
            budget=ActiveTimeBudget(root,2,clock=clock);budget.start();clock.value=10;budget.close('PAUSED')
            (root/'status.json').write_text(json.dumps(dict(budget_configured=True,
                max_active_hours=2,active_seconds=11,completed_stages=[])))
            for _ in range(2):
                with self.assertRaisesRegex(ValueError,'usage decreased'):
                    supervisor.supervise(root,root/'cache',root/'registry.json')
            self.assertEqual(json.loads((root/'status.json').read_text())['active_seconds'],11)

    def test_rejects_limit_different_from_last_supervisor_status_without_rewriting_either_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);clock=FakeClock()
            budget=ActiveTimeBudget(root,1,clock=clock);budget.start();budget.close('PAUSED')
            status_path=root/'status.json'
            status_path.write_text(json.dumps(dict(budget_configured=True,max_active_hours=2,
                active_seconds=0,completed_stages=[])))
            status_before=status_path.read_bytes();ledger_path=root/'active_time_budget.json'
            ledger_before=ledger_path.read_bytes()
            for _ in range(2):
                with self.assertRaisesRegex(ValueError,'differs from the last supervisor status'):
                    supervisor.supervise(root,root/'cache',root/'registry.json')
            self.assertEqual(status_path.read_bytes(),status_before)
            self.assertEqual(ledger_path.read_bytes(),ledger_before)

    def test_saved_analysis_bypasses_full_readiness_but_checks_operational_markers(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);analyzed=[]
            args=[str(RUNNER_PATH),'--mode','full','--stage','analyse','--output-dir',folder]
            with patch.object(sys,'argv',args), patch.object(runner,'analyse',side_effect=lambda path:analyzed.append(path)):
                runner.main()
                runner.finish_session('COMPLETED_REQUESTED_STAGE')
            self.assertEqual(analyzed,[Path(folder)])

            for name,exception in [('budget.stop',GlobalBudgetStopRequested),('operator.pause',runner.OperatorPauseRequested)]:
                marker=root/name;marker.write_text('stop')
                with patch.object(sys,'argv',args+(['--budget-stop-file',str(marker)] if name=='budget.stop'
                        else ['--pause-file',str(marker)])), patch.object(runner,'analyse') as analyze:
                    with self.assertRaises(exception):
                        runner.main()
                    analyze.assert_not_called()
                    runner.finish_session('PAUSED_BY_USER')
                marker.unlink()

    def test_marker_stops_worker_at_a_safe_checkpoint_with_exit_77_exception(self):
        with tempfile.TemporaryDirectory() as folder:
            marker=Path(folder)/'budget.stop'
            session=ExecutionSession(10,folder,budget_stop_file=marker)
            session.activate();marker.write_text('stop')
            with self.assertRaises(GlobalBudgetStopRequested):
                session.checkpoint()

    def test_rejects_duplicate_start_of_same_active_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            budget=ActiveTimeBudget(folder,1,clock=FakeClock());budget.start()
            with self.assertRaisesRegex(RuntimeError,'already running'):
                budget.start()

    def test_unclean_running_session_is_recorded_as_unknown_tail(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock()
            budget = ActiveTimeBudget(folder, 1, clock=clock); budget.start(); clock.value = 12; budget.checkpoint()
            resumed = ActiveTimeBudget(folder, None, clock=FakeClock(50000)); resumed.start()
            self.assertEqual(resumed.uncertain_interrupted_sessions, 1)
            resumed.close('PAUSED')

    def test_exhausted_start_refuses_new_work(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock()
            budget = ActiveTimeBudget(folder, .001, clock=clock); budget.start()
            clock.value = 3.6
            with self.assertRaises(BudgetExhausted):
                budget.checkpoint()
            budget.close('BUDGET_EXHAUSTED')
            with self.assertRaises(BudgetExhausted):
                ActiveTimeBudget(folder, None, clock=FakeClock(90)).start()

    def test_persisted_budget_stop_is_terminal_even_if_recorded_time_is_under_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'active_time_budget.json'
            path.write_text(json.dumps(dict(version=1,active_seconds=1,max_active_hours=2,
                status='BUDGET_EXHAUSTED',uncertain_interrupted_sessions=0)))
            with self.assertRaises(BudgetExhausted):
                ActiveTimeBudget(folder,None,clock=FakeClock()).start()

    def test_unconfigured_budget_preserves_unlimited_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            budget = ActiveTimeBudget(folder, None, clock=FakeClock())
            self.assertFalse(budget.enabled)
            budget.start(); budget.checkpoint(); budget.close('COMPLETED')
            self.assertFalse((Path(folder)/'active_time_budget.json').exists())

    def test_rejects_decreasing_monotonic_clock(self):
        with tempfile.TemporaryDirectory() as folder:
            clock = FakeClock(5)
            budget = ActiveTimeBudget(folder, 1, clock=clock); budget.start()
            clock.value = 4
            with self.assertRaises(ValueError):
                budget.checkpoint()

    def test_missing_ledger_after_budget_was_configured_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'status.json').write_text(json.dumps(dict(budget_configured=True,
                max_active_hours=2,active_seconds=40,completed_stages=[])))
            with self.assertRaisesRegex(ValueError,'ledger is missing'):
                supervisor.supervise(root,root/'cache',root/'registry.json')

    def test_supervisor_never_restarts_worker_after_budget_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); children=[]
            class Child:
                pid=321
                def wait(self,timeout=None): return 77
            def spawn(command,**kwargs):
                children.append(command);return Child()
            with patch.object(supervisor,'ROOT',root), patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                supervisor.supervise(root,root/'cache',root/'registry.json',max_active_hours=1)
            self.assertEqual(len(children),1)
            self.assertIn('--budget-stop-file',children[0])
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'BUDGET_EXHAUSTED')
            self.assertEqual(json.loads((root/'active_time_budget.json').read_text())['status'],'BUDGET_EXHAUSTED')

    def test_fake_clock_exhaustion_signals_child_and_keeps_heartbeating_until_exit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);clock=FakeClock();children=[];wait_calls=[]
            class Child:
                pid=321
                def wait(self,timeout=None):
                    wait_calls.append(timeout)
                    if len(wait_calls)==1:
                        clock.value+=3600
                        raise supervisor.subprocess.TimeoutExpired('fake',timeout)
                    if len(wait_calls)==2:
                        clock.value+=20
                        raise supervisor.subprocess.TimeoutExpired('fake',timeout)
                    return 77
            def spawn(command,**kwargs):
                children.append(command);return Child()
            with patch.object(supervisor,'ROOT',root), \
                 patch.object(supervisor,'ActiveTimeBudget',side_effect=lambda path,limit:ActiveTimeBudget(path,limit,clock=clock)), \
                 patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                supervisor.supervise(root,root/'cache',root/'registry.json',max_active_hours=1)
            self.assertEqual(len(children),1)
            self.assertTrue((root/'budget.stop').exists())
            self.assertEqual(wait_calls,[10,10,10])
            ledger=json.loads((root/'active_time_budget.json').read_text())
            self.assertEqual(ledger['active_seconds'],3620)
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'BUDGET_EXHAUSTED')

    def test_budget_gate_blocks_rollover_relaunch_after_limit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);clock=FakeClock();children=[]
            class Child:
                pid=321
                def wait(self,timeout=None):
                    clock.value+=3600
                    return 75
            def spawn(command,**kwargs):
                children.append(command);return Child()
            with patch.object(supervisor,'ROOT',root), \
                 patch.object(supervisor,'ActiveTimeBudget',side_effect=lambda path,limit:ActiveTimeBudget(path,limit,clock=clock)), \
                 patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                supervisor.supervise(root,root/'cache',root/'registry.json',max_active_hours=1)
            self.assertEqual(len(children),1)
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'BUDGET_EXHAUSTED')

    def test_supervisor_interrupt_reaps_owned_child_before_releasing_lock(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);children=[]
            class Child:
                pid=321
                terminated=False
                reaped=False
                def poll(self): return -15 if self.reaped else None
                def wait(self,timeout=None):
                    if not self.terminated:
                        raise KeyboardInterrupt
                    self.reaped=True
                    return -15
                def terminate(self): self.terminated=True
                def kill(self): self.terminated=True
            def spawn(command,**kwargs):
                child=Child();children.append(child);return child
            with patch.object(supervisor,'ROOT',root), patch.object(supervisor.subprocess,'Popen',side_effect=spawn):
                with self.assertRaises(KeyboardInterrupt):
                    supervisor.supervise(root,root/'cache',root/'registry.json',max_active_hours=1)
            self.assertEqual(len(children),1)
            self.assertTrue(children[0].terminated)
            self.assertTrue(children[0].reaped)
            self.assertEqual(json.loads((root/'active_time_budget.json').read_text())['status'],'PAUSED')
            with supervisor.exclusive_run(root):
                pass


if __name__ == '__main__':
    unittest.main()
