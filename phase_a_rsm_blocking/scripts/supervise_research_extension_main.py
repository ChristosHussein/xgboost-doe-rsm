"""Supervise the 10-stage main research extension with pause/resume & active-time ledger."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'phase_a_rsm_blocking'
if str(PACKAGE) not in sys.path:
    sys.path.insert(0, str(PACKAGE))

from extended.budget import ActiveTimeBudget, BudgetExhausted
from extended.common import atomic_json, exclusive_run
from scripts.run_research_extension_main import PROBE_ALLOWED_STAGES, STAGES
from scripts.supervise_research_extension import (
    BUDGET_EXIT,
    PAUSE_EXIT,
    ROLLOVER_EXIT,
    PausedByUser,
    SystemAwake,
    _event,
    _now,
    stop_child,
)


def control(root: Path, action: str) -> None:
    root = Path(root).resolve()
    marker = root / 'operator.pause'
    if action == 'pause':
        atomic_json(marker, dict(requested_at_utc=_now()))
        print('Pause requested; the worker will stop at its next safe checkpoint.')
        return
    status_path = root / 'status.json'
    saved_status = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
    ledger_path = Path(saved_status.get('budget_ledger', root / 'active_time_budget.json'))
    freeze = root / 'campaign' / 'source_freeze.json'
    progress = None
    if freeze.exists():
        proto = json.loads(freeze.read_text(encoding='utf-8'))['protocol']
        max_evals = int(proto['checkpoints'][-1])
        camp = root / 'campaign'
        from extended.extension_main import _case_list_for_dataset
        total_cases = 0
        done_cases = 0
        done_evals = 0
        for ds in proto['datasets']:
            for c in _case_list_for_dataset(ds, proto):
                total_cases += 1
                cdir = (camp / ds / 'fixed_search' / str(c['partition_id']) / c['initialization_id']
                        / str(c['optimizer_id']) / str(c['model_schedule_id']) / c['method_id'])
                if cdir.is_dir():
                    if (cdir / f'evaluation_{max_evals - 1:06d}.json').is_file():
                        done_cases += 1
                        done_evals += max_evals
                    else:
                        done_evals += sum(1 for _ in cdir.glob('evaluation_*.json'))
        progress = dict(
            scope='FIXED_SEARCH_PROGRESS',
            completed_cases=done_cases,
            total_cases=total_cases,
            completed_logical_evaluations=done_evals,
            expected_logical_evaluations=total_cases * max_evals,
            percent_fixed_search=round(100.0 * done_evals / max(1, total_cases * max_evals), 2),
        )
    print(json.dumps(dict(
        status=saved_status or None,
        active_time_budget=json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else None,
        pause_requested=marker.exists(),
        progress=progress,
    ), indent=2))


def supervise_main(
    root: Path,
    protocol_file: Path,
    cache: Path,
    registry: Path,
    *,
    through: str = 'readiness',
    resume: bool = False,
    resume_paused: bool = False,
    max_active_hours: float | None = None,
    download: bool = False,
    budget_ledger: Path | None = None,
) -> None:
    root = Path(root).resolve()
    protocol_file = Path(protocol_file).resolve()
    cache = Path(cache).resolve()
    registry = Path(registry).resolve()
    proto = json.loads(protocol_file.read_text(encoding='utf-8'))
    stage_sequence = (
        [s for s in STAGES if s in PROBE_ALLOWED_STAGES]
        if proto.get('mode') == 'probe'
        else list(STAGES)
    )
    if through not in stage_sequence:
        raise ValueError(f'Invalid --through stage {through} for mode {proto.get("mode")}')

    root.mkdir(parents=True, exist_ok=True)
    status_path = root / 'status.json'
    pause_file = root / 'operator.pause'
    budget_marker = root / 'budget.stop'
    previous = json.loads(status_path.read_text(encoding='utf-8')) if status_path.exists() else {}
    completed = list(previous.get('completed_stages', []))
    ledger = Path(budget_ledger or previous.get('budget_ledger', root / 'active_time_budget.json')).resolve()
    external_ledger = ledger.parent != root
    if ledger.name != 'active_time_budget.json':
        raise ValueError('Budget ledger must be named active_time_budget.json')
    if external_ledger and not ledger.is_file():
        raise ValueError('Shared budget ledger must already exist')
    if previous and Path(previous.get('budget_ledger', root / 'active_time_budget.json')).resolve() != ledger:
        raise ValueError('Resume budget ledger differs from saved supervisor state')
    if (previous or any(p.name != '.lock' for p in root.iterdir())) and not resume:
        raise ValueError('Existing main campaign requires --resume')
    if resume and not previous and not (root / 'campaign' / 'source_freeze.json').exists():
        raise ValueError('--resume requires an existing frozen campaign')

    campaign = root / 'campaign'
    child_script = ROOT / 'phase_a_rsm_blocking/scripts/run_research_extension_main.py'
    budget = None

    def status(state, stage, **extra):
        fields = {}
        if budget is not None and budget.enabled:
            fields = dict(
                budget_configured=True,
                active_seconds=budget.elapsed_seconds,
                max_active_hours=budget.max_active_hours,
                uncertain_interrupted_sessions=budget.uncertain_interrupted_sessions,
            )
        atomic_json(status_path, dict(
            state=state, stage=stage, updated_at_utc=_now(),
            supervisor_pid=os.getpid(), mode=proto['mode'], through=through,
            completed_stages=completed, campaign_dir=str(campaign),
            protocol_file=str(protocol_file), budget_ledger=str(ledger),
            **fields, **extra,
        ))

    def run_stage(stage: str):
        if stage in completed:
            return
        if pause_file.exists():
            status('PAUSED_BY_USER', stage, pause_requested=True)
            raise PausedByUser
        try:
            budget.checkpoint()
        except BudgetExhausted:
            atomic_json(budget_marker, dict(requested_at_utc=_now()))
            status('BUDGET_STOP_REQUESTED', stage)
            raise
        command = [
            sys.executable, str(child_script),
            '--stage', stage,
            '--protocol-file', str(protocol_file),
            '--cache', str(cache),
            '--access-registry', str(registry),
            '--output-dir', str(campaign),
            '--run-hours', '10',
            '--pause-file', str(pause_file),
            '--budget-stop-file', str(budget_marker),
        ]
        if stage == 'prepare' and download:
            command.append('--download')
        if stage != 'prepare' or resume or (campaign / 'source_freeze.json').exists():
            command.append('--resume')

        with (root / 'campaign.log').open('a', encoding='utf-8', buffering=1) as log:
            while True:
                if pause_file.exists():
                    status('PAUSED_BY_USER', stage, pause_requested=True)
                    raise PausedByUser
                status('RUNNING', stage, command=command)
                _event(root, 'stage_start', stage=stage, command=command)
                log.write(f'\n{_now()} {stage}\n')
                log.flush()
                child = subprocess.Popen(
                    command, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
                )
                try:
                    status('RUNNING', stage, command=command, worker_pid=child.pid)
                    budget_stop = False
                    while True:
                        try:
                            budget.checkpoint()
                        except BudgetExhausted:
                            if not budget_stop:
                                atomic_json(budget_marker, dict(requested_at_utc=_now()))
                                status('BUDGET_STOP_REQUESTED', stage, worker_pid=child.pid)
                                _event(root, 'budget_stop_requested', stage=stage, worker_pid=child.pid)
                                budget_stop = True
                        try:
                            code = child.wait(timeout=1)
                            break
                        except subprocess.TimeoutExpired:
                            continue
                    try:
                        budget.checkpoint()
                    except BudgetExhausted:
                        if not budget_stop:
                            atomic_json(budget_marker, dict(requested_at_utc=_now()))
                            status('BUDGET_STOP_REQUESTED', stage, worker_pid=child.pid)
                            budget_stop = True
                except BaseException:
                    stop_child(child)
                    raise
                _event(root, 'stage_exit', stage=stage, exit_code=code)
                if budget_stop or code == BUDGET_EXIT:
                    status('BUDGET_EXHAUSTED', stage, worker_exit_code=code)
                    raise BudgetExhausted('Overall active-time ceiling reached')
                if code == PAUSE_EXIT:
                    status('PAUSED_BY_USER', stage, worker_exit_code=code, pause_requested=True)
                    raise PausedByUser
                if code == ROLLOVER_EXIT:
                    if '--resume' not in command:
                        command.append('--resume')
                    try:
                        budget.checkpoint()
                    except BudgetExhausted:
                        atomic_json(budget_marker, dict(requested_at_utc=_now()))
                        status('BUDGET_EXHAUSTED', stage, worker_exit_code=code)
                        raise
                    continue
                if code:
                    status('FAILED_SAFE_STOP', stage, worker_exit_code=code, log=str(root / 'campaign.log'))
                    raise RuntimeError(f'{stage} worker failed with exit code {code}; inspect campaign.log')
                break
        if stage not in completed:
            completed.append(stage)
        status('RUNNING', stage)

    with ExitStack() as locks:
        locks.enter_context(exclusive_run(root))
        if ledger.parent != root:
            locks.enter_context(exclusive_run(ledger.parent))
        if resume_paused:
            pause_file.unlink(missing_ok=True)
        requested = max_active_hours if max_active_hours is not None else (None if ledger.exists() else 336.0)
        budget = ActiveTimeBudget(ledger.parent, requested)
        prior_budget = previous.get('budget_configured', False)
        expected_limit = previous.get('max_active_hours') if prior_budget else None
        minimum = previous.get('active_seconds') if prior_budget else None
        if ledger.parent != root:
            owner_path = ledger.parent / 'status.json'
            if not owner_path.is_file():
                raise ValueError('Shared ledger owner status is missing')
            owner = json.loads(owner_path.read_text(encoding='utf-8'))
            if (not owner.get('budget_configured') or not math.isfinite(owner.get('active_seconds', -1))
                    or owner.get('active_seconds', -1) < 0 or owner.get('max_active_hours', -1) <= 0):
                raise ValueError('Shared ledger owner status is malformed')
            expected_limit = owner['max_active_hours']
            minimum = max(minimum or 0.0, owner['active_seconds'])
        try:
            budget.start(expected_limit=expected_limit, minimum_elapsed=minimum)
        except BudgetExhausted:
            status('BUDGET_EXHAUSTED', 'startup')
            return
        with SystemAwake():
            try:
                if pause_file.exists():
                    budget.close('PAUSED')
                    status('PAUSED_BY_USER', previous.get('stage', 'startup'), pause_requested=True)
                    return
                for stage in stage_sequence[:stage_sequence.index(through) + 1]:
                    if stage not in completed:
                        budget.checkpoint()
                        run_stage(stage)
                exhausted = budget.close('COMPLETED')
                if exhausted:
                    status('BUDGET_EXHAUSTED', through)
                    return
                final_state = 'PROBE_COMPLETE' if proto['mode'] == 'probe' else (
                    'COMPLETED' if through == 'final_and_analyze' else f'COMPLETED_THROUGH_{through.upper()}'
                )
                status(final_state, through)
            except PausedByUser:
                exhausted = budget.close('PAUSED')
                status('BUDGET_EXHAUSTED' if exhausted else 'PAUSED_BY_USER',
                       previous.get('stage', 'operator_pause'), pause_requested=True)
            except BudgetExhausted:
                budget.close('BUDGET_EXHAUSTED')
                status('BUDGET_EXHAUSTED', json.loads(status_path.read_text()).get('stage', 'startup'))
            except BaseException as error:
                budget.close('PAUSED')
                status('FAILED_SAFE_STOP', json.loads(status_path.read_text()).get('stage', 'startup'), error=repr(error))
                raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', choices=['pause', 'status'])
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--protocol-file', type=Path)
    parser.add_argument('--through', choices=STAGES, default='readiness')
    parser.add_argument('--budget-ledger', type=Path)
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/regression_suite')
    parser.add_argument('--access-registry', type=Path, default=ROOT / 'data/prospective_final_access.json')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--resume-paused', action='store_true')
    parser.add_argument('--max-active-hours', type=float)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args(argv)
    if args.control:
        control(args.output_dir, args.control)
        return 0
    if not args.protocol_file:
        parser.error('Normal supervision requires --protocol-file')
    try:
        supervise_main(
            args.output_dir, args.protocol_file, args.cache, args.access_registry,
            through=args.through, resume=args.resume, resume_paused=args.resume_paused,
            max_active_hours=args.max_active_hours, download=args.download,
            budget_ledger=args.budget_ledger,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
