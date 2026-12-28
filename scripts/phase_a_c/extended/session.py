"""Bounded execution sessions, independent of scientific search budgets.

Shutdown is opt-in and is requested only after checkpoints are safely closed.
Errors never trigger shutdown. Windows applications may block an unforced
shutdown; this module deliberately never forces applications closed.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import os
import subprocess
import time

from extended.common import atomic_json


class SessionBudgetReached(Exception):
    pass


class OperatorPauseRequested(Exception):
    pass


class GlobalBudgetStopRequested(Exception):
    pass


class ExecutionSession:
    def __init__(self, hours, directory, shutdown=False, *, pause_file=None, budget_stop_file=None, clock=time.monotonic):
        if hours is not None and (not math.isfinite(hours) or hours <= 0):
            raise ValueError('Session hours must be finite and positive')
        if shutdown and (hours is None or os.name != 'nt'):
            raise ValueError('Automatic shutdown requires Windows and an explicit positive --run-hours')
        self.hours = hours
        self.directory = Path(directory)
        self.shutdown = shutdown
        self.pause_file = Path(pause_file) if pause_file is not None else None
        self.budget_stop_file = Path(budget_stop_file) if budget_stop_file is not None else None
        self.clock = clock
        self.started = clock()
        self.started_utc = datetime.now(timezone.utc).isoformat()
        self.path = None

    def activate(self):
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.path = self.directory/'execution_sessions'/(timestamp+'.json')
        self.finish('RUNNING', request_shutdown=False)

    def checkpoint(self):
        if self.budget_stop_file is not None and self.budget_stop_file.exists():
            raise GlobalBudgetStopRequested('Global active-time budget stop requested at a safe checkpoint')
        if self.pause_file is not None and self.pause_file.exists():
            raise OperatorPauseRequested('Operator pause requested at a safe checkpoint')
        if self.hours is not None and self.clock()-self.started >= self.hours*3600:
            raise SessionBudgetReached('Execution session budget reached at a safe checkpoint')
        self.finish('RUNNING')

    def finish(self, status, *, request_shutdown=False):
        if self.path is None:
            return  # Preparation/validation never activated a study session.
        if self.path is not None:
            atomic_json(self.path, dict(status=status, started_at_utc=self.started_utc,
                updated_at_utc=datetime.now(timezone.utc).isoformat(),
                elapsed_seconds=self.clock()-self.started, session_hours=self.hours,
                shutdown_requested=bool(request_shutdown and self.shutdown),
                resume='Rerun the same campaign command with --resume; session hours may change.',
                note='An active complete-fold evaluation may finish after the nominal session limit.'))
        if request_shutdown and self.shutdown:
            # No /f, and no positive /t (which would imply forced app closure).
            subprocess.run(['shutdown.exe', '/s', '/t', '0'], check=True)

    @staticmethod
    def clear_pause(pause_file):
        Path(pause_file).unlink(missing_ok=True)


_active = None


def configure(hours, directory, shutdown=False, pause_file=None, budget_stop_file=None):
    global _active
    _active = ExecutionSession(hours, directory, shutdown, pause_file=pause_file, budget_stop_file=budget_stop_file)
    return _active


def checkpoint_boundary():
    if _active is not None:
        _active.checkpoint()


def remaining_seconds():
    if _active is None or _active.hours is None:
        return None
    return max(0.,_active.hours*3600-(_active.clock()-_active.started))


def finish_session(status, *, request_shutdown=False):
    if _active is not None:
        _active.finish(status, request_shutdown=request_shutdown)
