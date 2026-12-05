"""Supervise the four-stage extension pilot with durable active-time accounting."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'phase_a_rsm_blocking'
sys.path.insert(0,str(PACKAGE))
from extended.common import atomic_json, exclusive_run
from extended.budget import ActiveTimeBudget, BudgetExhausted

ROLLOVER_EXIT, PAUSE_EXIT, BUDGET_EXIT = 75, 76, 77
STAGES=['prepare','pilot','plan','verify']

class PausedByUser(Exception): pass


def _now(): return datetime.now(timezone.utc).isoformat()

def _event(root, kind, **data):
    path=Path(root)/'execution_events.jsonl'
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:
        f.write(json.dumps(dict(at_utc=_now(),event=kind,**data),sort_keys=True)+'\n')

def control(root, action):
    root=Path(root).resolve()
    marker=root/'operator.pause'
    if action=='pause':
        atomic_json(marker,dict(requested_at_utc=_now()))
        print('Pause requested; the worker will stop at its next safe checkpoint.')
        return
    status_path=root/'status.json'
    saved_status=json.loads(status_path.read_text()) if status_path.exists() else {}
    ledger_path=Path(saved_status.get('budget_ledger',root/'active_time_budget.json'))
    freeze=root/'campaign'/'source_freeze.json'
    progress=None
    if freeze.exists():
        protocol=json.loads(freeze.read_text(encoding='utf-8'))['protocol']
        limit=protocol['checkpoints'][-1]
        count=0
        for dataset in protocol['datasets']:
            for partition in protocol['partition_ids']:
                for optimizer in protocol['optimizer_ids']:
                    for schedule in protocol['model_schedule_ids']:
                        for method in protocol['methods']:
                            directory=(root/'campaign'/dataset/str(partition)/protocol['initialization']/
                                       str(optimizer)/str(schedule)/method)
                            count+=sum((directory/f'evaluation_{i:06d}.json').is_file() for i in range(limit))
        expected=(len(protocol['datasets'])*len(protocol['partition_ids'])*len(protocol['optimizer_ids'])*
                  len(protocol['model_schedule_ids'])*len(protocol['methods'])*limit)
        progress=dict(scope='SEARCH_ONLY',completed_logical_evaluations=count,
                      expected_logical_evaluations=expected)
    print(json.dumps(dict(status=json.loads(status_path.read_text()) if status_path.exists() else None,
        active_time_budget=json.loads(ledger_path.read_text()) if ledger_path.exists() else None,
        pause_requested=marker.exists(),search_progress=progress),indent=2))

def stop_child(child):
    if child.poll() is not None: return
    try: child.terminate()
    except OSError: pass
    try: child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill(); child.wait()


class SystemAwake:
    """Prevent system sleep while a supervised collection is actively running."""
    def __enter__(self):
        self.previous = None
        if os.name == 'nt':
            import ctypes
            self.kernel = ctypes.windll.kernel32
            self.previous = self.kernel.SetThreadExecutionState(0x80000000 | 0x00000001)
            if not self.previous:
                raise OSError('SetThreadExecutionState failed; cannot guarantee the PC stays awake')
        return self

    def __exit__(self, *_):
        if self.previous:
            self.kernel.SetThreadExecutionState(0x80000000)

def supervise(root, cache, registry, *, mode, device='cpu', through='verify',
              resume=False, resume_paused=False, max_active_hours=None, download=False,
              profile=None, budget_ledger=None):
    root=Path(root).resolve(); cache=Path(cache).resolve(); registry=Path(registry).resolve()
    if through not in STAGES: raise ValueError('Invalid --through stage')
    root.mkdir(parents=True,exist_ok=True)
    status_path=root/'status.json'; pause_file=root/'operator.pause'; budget_marker=root/'budget.stop'
    previous=json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
    completed=list(previous.get('completed_stages',[]))
    profile=profile or previous.get('profile','pilot')
    ledger=Path(budget_ledger or previous.get('budget_ledger',root/'active_time_budget.json')).resolve()
    external_ledger=ledger.parent != root
    if ledger.name != 'active_time_budget.json': raise ValueError('Budget ledger must be named active_time_budget.json')
    if external_ledger and not ledger.is_file(): raise ValueError('Shared budget ledger must already exist')
    if previous and (previous.get('profile','pilot') != profile or Path(previous.get('budget_ledger',root/'active_time_budget.json')).resolve() != ledger):
        raise ValueError('Resume profile or budget ledger differs from saved supervisor state')
    if profile in ('runtime_probe', 'magic_pilot', 'magic_runtime_probe') and (mode != 'pilot' or not external_ledger):
        raise ValueError('Secondary pilot/probe profiles require pilot mode and an existing shared budget ledger')
    if (previous or any(root.iterdir())) and not resume:
        # A newly created output directory is empty; existing evidence requires explicit resume.
        if previous or any(p.name not in {'.lock'} for p in root.iterdir()):
            raise ValueError('Existing extension campaign requires --resume')
    if resume and not previous and not (root/'campaign'/'source_freeze.json').exists():
        raise ValueError('--resume requires an existing frozen campaign')
    campaign=root/'campaign'
    child_script=ROOT/'phase_a_rsm_blocking/scripts/run_research_extension.py'
    budget=None

    def status(state, stage, **extra):
        fields={}
        if budget is not None and budget.enabled:
            fields=dict(budget_configured=True,active_seconds=budget.elapsed_seconds,
                max_active_hours=budget.max_active_hours,
                uncertain_interrupted_sessions=budget.uncertain_interrupted_sessions)
        atomic_json(status_path,dict(state=state,stage=stage,updated_at_utc=_now(),
            supervisor_pid=os.getpid(),mode=mode,through=through,completed_stages=completed,
            campaign_dir=str(campaign),profile=profile,budget_ledger=str(ledger),**fields,**extra))

    def run_stage(stage):
        if stage in completed: return
        if pause_file.exists():
            status('PAUSED_BY_USER',stage,pause_requested=True)
            raise PausedByUser
        try: budget.checkpoint()
        except BudgetExhausted:
            atomic_json(budget_marker,dict(requested_at_utc=_now()))
            status('BUDGET_STOP_REQUESTED',stage)
            raise
        command=[sys.executable,str(child_script),'--stage',stage,'--mode',mode,
            '--cache',str(cache),'--access-registry',str(registry),'--output-dir',str(campaign),
            '--device',device,'--run-hours','10','--pause-file',str(pause_file),
            '--budget-stop-file',str(budget_marker)]
        if profile != 'pilot': command.extend(['--profile',profile])
        if stage=='prepare' and download: command.append('--download')
        if stage!='prepare' or resume or (campaign/'source_freeze.json').exists(): command.append('--resume')
        rollover=False
        with (root/'campaign.log').open('a',encoding='utf-8',buffering=1) as log:
            while True:
                if pause_file.exists():
                    status('PAUSED_BY_USER',stage,pause_requested=True)
                    raise PausedByUser
                status('RUNNING',stage,command=command)
                _event(root,'stage_start',stage=stage,command=command)
                log.write(f'\n{_now()} {stage}\n'); log.flush()
                child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                try:
                    status('RUNNING',stage,command=command,worker_pid=child.pid)
                    budget_stop=False
                    while True:
                        try:
                            budget.checkpoint()
                        except BudgetExhausted:
                            if not budget_stop:
                                atomic_json(budget_marker,dict(requested_at_utc=_now()))
                                status('BUDGET_STOP_REQUESTED',stage,worker_pid=child.pid)
                                _event(root,'budget_stop_requested',stage=stage,worker_pid=child.pid)
                                budget_stop=True
                        try:
                            code=child.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    try:
                        budget.checkpoint()
                    except BudgetExhausted:
                        if not budget_stop:
                            atomic_json(budget_marker,dict(requested_at_utc=_now()))
                            status('BUDGET_STOP_REQUESTED',stage,worker_pid=child.pid)
                            budget_stop=True
                except BaseException:
                    stop_child(child); raise
                _event(root,'stage_exit',stage=stage,exit_code=code)
                if budget_stop or code==BUDGET_EXIT:
                    status('BUDGET_EXHAUSTED',stage,worker_exit_code=code)
                    raise BudgetExhausted('Overall active-time ceiling reached')
                if code==PAUSE_EXIT:
                    status('PAUSED_BY_USER',stage,worker_exit_code=code,pause_requested=True)
                    raise PausedByUser
                if code==ROLLOVER_EXIT:
                    if '--resume' not in command: command.append('--resume')
                    rollover=True
                    try: budget.checkpoint()
                    except BudgetExhausted:
                        atomic_json(budget_marker,dict(requested_at_utc=_now()))
                        status('BUDGET_EXHAUSTED',stage,worker_exit_code=code)
                        raise
                    continue
                if code:
                    status('FAILED_SAFE_STOP',stage,worker_exit_code=code,log=str(root/'campaign.log'))
                    raise RuntimeError(f'{stage} worker failed with exit code {code}; inspect campaign.log')
                break
        if stage not in completed: completed.append(stage)
        status('RUNNING',stage)

    with ExitStack() as locks:
        locks.enter_context(exclusive_run(root))
        if ledger.parent != root:
            locks.enter_context(exclusive_run(ledger.parent))
        if resume_paused:
            pause_file.unlink(missing_ok=True)
        # First launch freezes 336 hours unless explicitly narrowed. Resume reads the
        # immutable ledger value by omitting a new request when one already exists.
        requested=(max_active_hours if max_active_hours is not None else
                   (None if ledger.exists() else 336.0))
        budget=ActiveTimeBudget(ledger.parent,requested)
        prior_budget=previous.get('budget_configured',False)
        if prior_budget and (isinstance(previous.get('max_active_hours'),bool) or
                not isinstance(previous.get('max_active_hours'),(int,float)) or
                not isinstance(previous.get('active_seconds'),(int,float)) or
                not math.isfinite(previous['max_active_hours']) or not math.isfinite(previous['active_seconds']) or
                previous['max_active_hours'] <= 0 or previous['active_seconds'] < 0):
            raise ValueError('Prior supervisor budget status is malformed; refusing to resume')
        if prior_budget and not budget.path.exists():
            raise ValueError('Configured overall budget ledger is missing; refusing a fresh allowance')
        expected_limit=previous.get('max_active_hours') if prior_budget else None
        minimum=previous.get('active_seconds') if prior_budget else None
        if ledger.parent != root:
            owner_path=ledger.parent/'status.json'
            if not owner_path.is_file(): raise ValueError('Shared ledger owner status is missing')
            owner=json.loads(owner_path.read_text(encoding='utf-8'))
            if (not owner.get('budget_configured') or isinstance(owner.get('active_seconds'),bool)
                    or not isinstance(owner.get('active_seconds'),(int,float))
                    or isinstance(owner.get('max_active_hours'),bool)
                    or not isinstance(owner.get('max_active_hours'),(int,float))
                    or not math.isfinite(owner['active_seconds']) or owner['active_seconds'] < 0
                    or not math.isfinite(owner['max_active_hours']) or owner['max_active_hours'] <= 0):
                raise ValueError('Shared ledger owner status is malformed')
            if expected_limit is not None and expected_limit != owner['max_active_hours']:
                raise ValueError('Shared ledger limit differs from owner status')
            expected_limit=owner['max_active_hours']
            minimum=max(minimum or 0,owner['active_seconds'])
        try:
            budget.start(expected_limit=expected_limit,minimum_elapsed=minimum)
        except BudgetExhausted:
            status('BUDGET_EXHAUSTED','startup'); return
        with SystemAwake():
            try:
                if pause_file.exists():
                    budget.close('PAUSED')
                    status('PAUSED_BY_USER',previous.get('stage','startup'),pause_requested=True)
                    return
                for stage in STAGES[:STAGES.index(through)+1]:
                    if stage not in completed:
                        budget.checkpoint()
                        run_stage(stage)
                exhausted=budget.close('COMPLETED')
                if exhausted:
                    status('BUDGET_EXHAUSTED',through); return
                states={'prepare':'PREPARED','pilot':'PILOT_COMPLETE','plan':'PILOT_PLANNED','verify':'PILOT_VERIFIED'}
                status(states[through],through,readiness='MAIN_NOT_READY')
            except PausedByUser:
                exhausted=budget.close('PAUSED')
                status('BUDGET_EXHAUSTED' if exhausted else 'PAUSED_BY_USER',previous.get('stage','operator_pause'),pause_requested=True)
            except BudgetExhausted:
                budget.close('BUDGET_EXHAUSTED')
                status('BUDGET_EXHAUSTED',json.loads(status_path.read_text()).get('stage','startup'))
            except BaseException as error:
                budget.close('PAUSED')
                status('FAILED_SAFE_STOP',json.loads(status_path.read_text()).get('stage','startup'),error=repr(error))
                raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',choices=['pause','status'])
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--mode',choices=['smoke','pilot'])
    parser.add_argument('--profile',choices=['pilot','runtime_probe','magic_pilot','magic_runtime_probe'])
    parser.add_argument('--budget-ledger',type=Path)
    parser.add_argument('--through',choices=STAGES,default='verify')
    parser.add_argument('--cache',type=Path,default=ROOT/'data/regression_suite')
    parser.add_argument('--access-registry',type=Path,default=ROOT/'data/prospective_final_access.json')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--resume-paused',action='store_true')
    parser.add_argument('--max-active-hours',type=float,help='Immutable overall active-time ceiling; first launch defaults to 336 hours')
    parser.add_argument('--download',action='store_true',help='Permit explicit source downloads during prepare')
    args=parser.parse_args(argv)
    if args.control:
        control(args.output_dir,args.control); return 0
    if not args.mode: parser.error('Normal supervision requires --mode smoke|pilot')
    try:
        supervise(args.output_dir,args.cache,args.access_registry,mode=args.mode,device=args.device,
            through=args.through,resume=args.resume,resume_paused=args.resume_paused,
            max_active_hours=args.max_active_hours,download=args.download,
            profile=args.profile,budget_ledger=args.budget_ledger)
    except Exception as exc:
        print(str(exc),file=sys.stderr); return 1
    return 0

if __name__=='__main__': raise SystemExit(main())
