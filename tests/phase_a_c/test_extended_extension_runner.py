from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import json
import subprocess
import numpy as np
from types import SimpleNamespace

from runners import run_research_extension as runner
from runners.run_research_extension import protocol, synthetic_bundle


class ExtensionRunnerTests(unittest.TestCase):
    def test_runtime_probe_profile_and_default_compatibility(self):
        default=protocol('pilot','cuda')
        self.assertEqual(default,protocol('pilot','cuda',profile='pilot'))
        probe=protocol('pilot','cuda',profile='runtime_probe')
        self.assertEqual(probe['use'],'RUNTIME_PROBE_DEVELOPMENT_ONLY')
        self.assertEqual((probe['partition_ids'],probe['optimizer_ids'],probe['model_schedule_ids']),([0],[4,5],[0]))
        self.assertEqual(probe['checkpoints'],[28,56,112])
        self.assertEqual(probe['temporal_train_fractions'],{'0':0.8})
        for key in ('datasets','master_seed','device','capacity_grid'):
            self.assertEqual(probe[key],default[key])
        with self.assertRaises(ValueError): protocol('smoke','cpu',profile='runtime_probe')
        with tempfile.TemporaryDirectory() as tmp:
            runner.freeze_source(Path(tmp),probe,resume=False)
            with self.assertRaisesRegex(ValueError,'exact frozen source'):
                runner.freeze_source(Path(tmp),default,resume=True)

    def test_smoke_protocol_is_synthetic_and_keeps_paired_checkpoint_semantics(self):
        p=protocol('smoke','cpu')
        self.assertEqual(p['datasets'],['synthetic_fixture'])
        self.assertEqual(p['use'],'SYNTHETIC_DEVELOPMENT_ONLY')
        self.assertEqual(p['checkpoints'],[28,30])
        self.assertEqual(p['methods'],['Planned_CCD','Sequential_CCD_GP'])
        self.assertEqual(p['partition_ids'],[0])
        self.assertEqual(p['model_schedule_ids'],[0,1])
        self.assertEqual(p['temporal_train_fractions'],{'0':0.8})
        self.assertEqual(p['timing'],dict(enabled=True,warmup=5,calls=10,scope='FROZEN_ENGINEERING_ONLY'))

    def test_synthetic_fixture_does_not_need_real_registry_or_download(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle=synthetic_bundle(Path(tmp))
            self.assertEqual(bundle.x.shape[0],len(bundle.y))
            self.assertEqual(bundle.row_ids.shape,(len(bundle.y),))
            self.assertEqual(bundle.metadata['exposure_history'],'SYNTHETIC_FIXTURE')
            self.assertTrue((Path(tmp)/'synthetic_development.npz').is_file())
            self.assertFalse((Path(tmp)/'prospective_final_access.json').exists())

    def test_frozen_protocol_and_source_manifest_cannot_change_on_resume(self):
        selected=protocol('smoke','cpu')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            runner.freeze_source(root,selected,resume=False)
            with self.assertRaisesRegex(ValueError,'exact frozen source'):
                runner.freeze_source(root,dict(selected,master_seed=selected['master_seed']+1),resume=True)
            with patch.object(runner,'source_manifest',return_value={'tampered.py':'0'*64}):
                with self.assertRaisesRegex(ValueError,'exact frozen source'):
                    runner.freeze_source(root,selected,resume=True)

    def test_synthetic_data_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            synthetic_bundle(root)
            path=root/'synthetic_development.npz'
            with np.load(path,allow_pickle=False) as data:
                x,y,row_ids=data['x'],data['y'],data['row_ids']
            y[0]+=1
            np.savez_compressed(path,x=x,y=y,row_ids=row_ids)
            with self.assertRaisesRegex(ValueError,'fixture differs'):
                synthetic_bundle(root)

    def test_verify_rejects_a_tampered_saved_planning_report(self):
        from extended.common import atomic_json, digest
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); p=protocol('smoke','cpu')
            atomic_json(root/'measurement_contract.json',{'protocol_sha256':digest(p)})
            summary={'schema':runner.PROTOCOL_VERSION,'status':'PILOT_RUNNABLE'}
            atomic_json(root/'synthetic_fixture'/'pilot_summary.json',summary)
            atomic_json(root/'pilot_run.json',{'schema':runner.PROTOCOL_VERSION,
                'status':'PILOT_RUNNABLE','datasets':[summary]})
            expected={'status':'MAIN_NOT_READY','readiness':'UNRESOLVED'}
            atomic_json(root/'planning_report.json',expected)
            args=SimpleNamespace(output_dir=root)
            with patch('extended.extension_planning.reconstruct_pilot',return_value=expected):
                self.assertEqual(runner.verify(args,p)['status'],'PILOT_VERIFIED')
            atomic_json(root/'planning_report.json',dict(expected,unexpected='tampered'))
            with patch('extended.extension_planning.reconstruct_pilot',return_value=expected):
                with self.assertRaisesRegex(ValueError,'differs from reconstructed'):
                    runner.verify(args,p)

    def test_synthetic_collection_plan_verify_and_calibration_tamper(self):
        import extended.extension_search as search
        from tests.phase_a_c.test_extended_extension_search import fake_evaluation

        class Model:
            def predict(self, values): return np.zeros(len(values))
            def __getitem__(self, index): return self
            def get_booster(self):
                class Booster:
                    def save_config(self): return '{"learner":{"generic_param":{"device":"cpu"}}}'
                return Booster()

        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            p=dict(protocol('smoke','cpu'), optimizer_ids=[0], model_schedule_ids=[0],
                   checkpoints=[28], capacity_grid=[3], timing={'enabled':False})
            args=SimpleNamespace(output_dir=root,mode='smoke',resume=False)
            runner.freeze_source(root,p,resume=False)
            runner.prepare(args,p)
            with patch.object(search,'_evaluate',fake_evaluation), patch.object(search,'fit_model',return_value=Model()):
                runner.run_pilot(args,p)
            self.assertEqual(runner.plan(args,p)['status'],'MAIN_NOT_READY')
            self.assertEqual(runner.verify(args,p)['status'],'PILOT_VERIFIED')
            report_path=root/'planning_report.json'
            report_bytes=report_path.read_bytes()
            report=json.loads(report_bytes)
            report['readiness']='READY_FOR_MAIN'
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'readiness unresolved'):
                runner.verify(args,p)
            self.assertEqual(json.loads(report_path.read_text())['readiness'],'READY_FOR_MAIN')
            report_path.write_bytes(report_bytes)
            contract_path=root/'measurement_contract.json'
            contract_bytes=contract_path.read_bytes()
            contract=json.loads(contract_bytes)
            contract['datasets']['synthetic_fixture']['x_sha256']='0'*64
            contract_path.write_text(json.dumps(contract))
            with self.assertRaisesRegex(ValueError,'outer frozen data identity'):
                runner.plan(args,p)
            contract_path.write_bytes(contract_bytes)
            case_dir=next((root/'synthetic_fixture'/'0'/'ccd').glob('*/*/Planned_CCD'))
            extra=case_dir/'evaluation_999999.json'
            extra.write_text('{}')
            with self.assertRaisesRegex(ValueError,'missing or unexpected records'):
                runner.plan(args,p)
            extra.unlink()
            path=next((root/'synthetic_fixture'/'capacity_calibration'/'0').glob('*/evaluation.json'))
            evidence=json.loads(path.read_text())
            evidence['payload']['val_loss'] += 1
            path.write_text(json.dumps(evidence))
            with self.assertRaisesRegex(ValueError,'identity/checksum'):
                runner.plan(args,p)


class SupervisorTests(unittest.TestCase):
    def test_shared_ledger_rejects_reset_and_resume_changes(self):
        from runners import supervise_research_extension as supervisor
        from extended.common import atomic_json, exclusive_run
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); owner=base/'owner'; probe=base/'probe'
            ledger=owner/'active_time_budget.json'
            atomic_json(ledger,dict(version=1,active_seconds=10,max_active_hours=336,
                uncertain_interrupted_sessions=0,status='COMPLETED'))
            atomic_json(owner/'status.json',dict(budget_configured=True,active_seconds=20,max_active_hours=336))
            kwargs=dict(mode='pilot',profile='runtime_probe',budget_ledger=ledger,through='prepare')
            with self.assertRaisesRegex(ValueError,'usage decreased'):
                supervisor.supervise(probe,base/'cache',base/'registry',**kwargs)
            with exclusive_run(owner):
                with self.assertRaises(OSError):
                    supervisor.supervise(probe,base/'cache',base/'registry',**kwargs)
            atomic_json(probe/'status.json',dict(profile='runtime_probe',budget_ledger=str(ledger)))
            with self.assertRaisesRegex(ValueError,'profile or budget ledger'):
                supervisor.supervise(probe,base/'cache',base/'registry',mode='pilot',profile='pilot',resume=True)

    def test_shared_ledger_rejects_invalid_owner_numbers(self):
        from runners import supervise_research_extension as supervisor
        from extended.common import atomic_json
        for elapsed,limit in [(float('nan'),336),(float('inf'),336),(-1,336),(0,float('nan')),(0,float('inf')),(0,0)]:
            with self.subTest(elapsed=elapsed,limit=limit), tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp); owner=base/'owner'; ledger=owner/'active_time_budget.json'
                atomic_json(ledger,dict(version=1,active_seconds=10,max_active_hours=336,
                    uncertain_interrupted_sessions=0,status='COMPLETED'))
                (owner/'status.json').write_text(json.dumps(dict(
                    budget_configured=True,active_seconds=elapsed,max_active_hours=limit)))
                with self.assertRaisesRegex(ValueError,'owner status is malformed'):
                    supervisor.supervise(base/'probe',base/'cache',base/'registry',mode='pilot',
                        profile='runtime_probe',budget_ledger=ledger,through='prepare')

    def test_shared_ledger_and_profile_recover_on_resume(self):
        from runners import supervise_research_extension as supervisor
        from extended.common import atomic_json
        class Clock:
            value=0.
            def __call__(self): return self.value
        clock=Clock(); real_budget=supervisor.ActiveTimeBudget; commands=[]
        def budget_factory(directory,hours): return real_budget(directory,hours,clock=clock)
        class Child:
            pid=123
            def __init__(self,code): self.code=code
            def wait(self,timeout=None):
                clock.value+=5
                return self.code
        def popen(command,**kwargs):
            commands.append(command)
            return Child(76 if len(commands)==1 else 0)
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); owner=base/'owner'; probe=base/'probe'; ledger=owner/'active_time_budget.json'
            atomic_json(ledger,dict(version=1,active_seconds=10,max_active_hours=336,
                uncertain_interrupted_sessions=0,status='COMPLETED'))
            atomic_json(owner/'status.json',dict(budget_configured=True,active_seconds=10,max_active_hours=336))
            with patch.object(supervisor,'ActiveTimeBudget',side_effect=budget_factory), \
                 patch.object(supervisor.subprocess,'Popen',side_effect=popen), \
                 patch.object(supervisor,'SystemAwake'):
                supervisor.supervise(probe,base/'cache',base/'registry',mode='pilot',
                    profile='runtime_probe',budget_ledger=ledger,through='prepare')
                first=json.loads(ledger.read_text())['active_seconds']
                supervisor.supervise(probe,base/'cache',base/'registry',mode='pilot',
                    through='prepare',resume=True,resume_paused=True)
            self.assertGreater(first,10)
            self.assertGreater(json.loads(ledger.read_text())['active_seconds'],first)
            self.assertFalse((probe/'active_time_budget.json').exists())
            for command in commands:
                self.assertEqual(command[command.index('--profile')+1],'runtime_probe')
            self.assertEqual(json.loads((probe/'status.json').read_text())['budget_ledger'],str(ledger.resolve()))

    def test_status_counts_only_frozen_search_case_evaluations(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from runners import supervise_research_extension as supervisor
        from extended.common import atomic_json
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); campaign=root/'campaign'
            p=dict(protocol('smoke','cpu'),optimizer_ids=[0],model_schedule_ids=[0],checkpoints=[28])
            atomic_json(campaign/'source_freeze.json',{'protocol':p})
            case=campaign/'synthetic_fixture'/'0'/'ccd'/'0'/'0'/'Planned_CCD'
            case.mkdir(parents=True)
            (case/'evaluation_000000.json').write_text('{}')
            (case/'evaluation_000028.json').write_text('{}')
            (campaign/'synthetic_fixture'/'capacity_calibration').mkdir()
            (campaign/'synthetic_fixture'/'capacity_calibration'/'evaluation_000001.json').write_text('{}')
            output=StringIO()
            with redirect_stdout(output): supervisor.control(root,'status')
            progress=json.loads(output.getvalue())['search_progress']
            self.assertEqual(progress['completed_logical_evaluations'],1)
            self.assertEqual(progress['expected_logical_evaluations'],56)

    def _run(self,root,results,limit=.01,exhaust_on_rollover=False):
        from runners import supervise_research_extension as supervisor
        class Clock:
            value=0.
            def __call__(self): return self.value
        clock=Clock()
        real_budget=supervisor.ActiveTimeBudget
        def budget_factory(directory,hours):
            return real_budget(directory,hours,clock=clock)
        class Child:
            pid=123
            def __init__(self,code): self.code=code; self.terminated=False; self.waited=False
            def poll(self): return self.code if self.waited else None
            def terminate(self): self.terminated=True
            def kill(self): self.terminated=True
            def wait(self,timeout=None):
                self.waited=True
                if self.code==75 and exhaust_on_rollover: clock.value+=limit*3600+1
                return self.code
        children=[]
        def popen(*args,**kwargs):
            child=Child(results[len(children)])
            children.append(child)
            return child
        with patch.object(supervisor,'ActiveTimeBudget',side_effect=budget_factory), \
             patch.object(supervisor.subprocess,'Popen',side_effect=popen), \
             patch.object(supervisor,'SystemAwake'):
            supervisor.supervise(root,root/'cache',root/'registry',mode='smoke',through='prepare',
                max_active_hours=limit)
        return children

    def test_pause_code_does_not_restart_child_and_preserves_budget_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            children=self._run(root,[76])
            self.assertEqual(len(children),1)
            status=json.loads((root/'status.json').read_text())
            self.assertEqual(status['state'],'PAUSED_BY_USER')
            self.assertTrue((root/'active_time_budget.json').is_file())
            (root/'active_time_budget.json').unlink()
            from runners import supervise_research_extension as supervisor
            with self.assertRaisesRegex(ValueError,'ledger is missing'):
                supervisor.supervise(root,root/'cache',root/'registry',mode='smoke',through='prepare',resume=True)

    def test_exhausted_budget_stops_before_rollover_child_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            children=self._run(root,[75,0],limit=.0001,exhaust_on_rollover=True)
            self.assertEqual(len(children),1)
            status=json.loads((root/'status.json').read_text())
            self.assertEqual(status['state'],'BUDGET_EXHAUSTED')

    def test_budget_accounting_continues_while_stopped_child_exits(self):
        from runners import supervise_research_extension as supervisor
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            class Clock:
                value=0.
                def __call__(self): return self.value
            clock=Clock(); real_budget=supervisor.ActiveTimeBudget
            def budget_factory(directory,hours): return real_budget(directory,hours,clock=clock)
            class Child:
                pid=321
                count=0
                def poll(self): return None
                def terminate(self): pass
                def kill(self): pass
                def wait(self,timeout=None):
                    self.count+=1
                    if self.count==1:
                        clock.value+=2.
                        raise subprocess.TimeoutExpired('fake',timeout)
                    return 77
            with patch.object(supervisor,'ActiveTimeBudget',side_effect=budget_factory), \
                 patch.object(supervisor.subprocess,'Popen',return_value=Child()), \
                 patch.object(supervisor,'SystemAwake'):
                supervisor.supervise(root,root/'cache',root/'registry',mode='smoke',through='prepare',
                    max_active_hours=.0001)
            ledger=json.loads((root/'active_time_budget.json').read_text())
            self.assertGreaterEqual(ledger['active_seconds'],2.)
            self.assertEqual(ledger['status'],'BUDGET_EXHAUSTED')

    def test_session_rollover_resumes_but_worker_budget_stop_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            children=self._run(root,[75,0])
            self.assertEqual(len(children),2)
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'PREPARED')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            children=self._run(root,[77,0])
            self.assertEqual(len(children),1)
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'BUDGET_EXHAUSTED')

    def test_pause_can_resume_without_resetting_overall_active_time(self):
        from runners import supervise_research_extension as supervisor
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self._run(root,[76])
            ledger_before=json.loads((root/'active_time_budget.json').read_text())
            child=type('Child',(),{'pid':789,'poll':lambda self:None,'wait':lambda self,timeout=None:0,
                'terminate':lambda self:None,'kill':lambda self:None})()
            with patch.object(supervisor.subprocess,'Popen',return_value=child), \
                 patch.object(supervisor,'SystemAwake'):
                supervisor.supervise(root,root/'cache',root/'registry',mode='smoke',through='prepare',
                    resume=True,resume_paused=True)
            ledger_after=json.loads((root/'active_time_budget.json').read_text())
            self.assertEqual(ledger_after['max_active_hours'],ledger_before['max_active_hours'])
            self.assertGreaterEqual(ledger_after['active_seconds'],ledger_before['active_seconds'])
            self.assertEqual(json.loads((root/'status.json').read_text())['state'],'PREPARED')

    def test_owned_child_is_terminated_when_status_write_fails(self):
        from runners import supervise_research_extension as supervisor
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            children=[]
            class Child:
                pid=456
                stopped=False
                def poll(self): return None
                def terminate(self): self.stopped=True
                def wait(self,timeout=None): return 1
                def kill(self): self.stopped=True
            child=Child()
            def popen(*args,**kwargs): children.append(child); return child
            real_atomic=supervisor.atomic_json
            def broken_status(path,value):
                if Path(path).name=='status.json' and value.get('worker_pid')==child.pid:
                    raise OSError('simulated status write failure')
                return real_atomic(path,value)
            with patch.object(supervisor.subprocess,'Popen',side_effect=popen), \
                 patch.object(supervisor,'SystemAwake'), \
                 patch.object(supervisor,'atomic_json',side_effect=broken_status):
                with self.assertRaisesRegex(OSError,'status write failure'):
                    supervisor.supervise(root,root/'cache',root/'registry',mode='smoke',through='prepare',
                        max_active_hours=1)
            self.assertTrue(child.stopped)

if __name__=='__main__': unittest.main()
