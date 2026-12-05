"""Persistent supervisor-owned active-time accounting."""
import json
import math
from pathlib import Path
import time

from extended.common import atomic_json


class BudgetExhausted(Exception):
    pass


class ActiveTimeBudget:
    def __init__(self, root, max_active_hours=None, *, clock=time.monotonic):
        if max_active_hours is not None and (isinstance(max_active_hours, bool)
                or not isinstance(max_active_hours, (int, float))
                or not math.isfinite(max_active_hours) or max_active_hours <= 0):
            raise ValueError('--max-active-hours must be finite and positive')
        self.path = Path(root)/'active_time_budget.json'
        self.requested_limit = max_active_hours
        self.clock = clock
        self.enabled = max_active_hours is not None or self.path.exists()
        self.elapsed_seconds = 0.
        self.max_active_hours = max_active_hours
        self.uncertain_interrupted_sessions = 0
        self._last = None

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding='utf-8'))
            elapsed = data['active_seconds']
            limit = data['max_active_hours']
            interruptions = data['uncertain_interrupted_sessions']
            status = data['status']
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ValueError('Persistent active-time ledger is malformed; refusing to continue') from error
        if (data.get('version') != 1 or isinstance(elapsed, bool) or not isinstance(elapsed, (int, float))
                or not math.isfinite(elapsed) or elapsed < 0
                or isinstance(limit, bool) or not isinstance(limit, (int, float))
                or not math.isfinite(limit) or limit <= 0
                or isinstance(interruptions, bool) or not isinstance(interruptions, int) or interruptions < 0
                or status not in {'RUNNING', 'PAUSED', 'COMPLETED', 'BUDGET_EXHAUSTED'}):
            raise ValueError('Persistent active-time ledger has invalid values; refusing to continue')
        if self.requested_limit is not None and self.requested_limit != limit:
            raise ValueError('Persisted active-time limit cannot be changed on resume')
        self.elapsed_seconds = float(elapsed)
        self.max_active_hours = limit
        self.uncertain_interrupted_sessions = interruptions
        self._previous_status = status

    def _save(self, status):
        atomic_json(self.path, dict(version=1, active_seconds=self.elapsed_seconds,
            max_active_hours=self.max_active_hours, status=status,
            uncertain_interrupted_sessions=self.uncertain_interrupted_sessions,
            uncertainty_note='Each prior RUNNING session has an unknown unmeasured tail; only durable active seconds are charged.'))

    def start(self, *, expected_limit=None, minimum_elapsed=None):
        if self._last is not None:
            raise RuntimeError('Active-time budget session is already running')
        if not self.enabled:
            return
        if self.path.exists():
            self._read()
            if expected_limit is not None and expected_limit != self.max_active_hours:
                raise ValueError('Active-time limit differs from the last supervisor status')
            if minimum_elapsed is not None and self.elapsed_seconds < minimum_elapsed:
                raise ValueError('Active-time ledger usage decreased below the last supervisor status')
            if self._previous_status == 'BUDGET_EXHAUSTED':
                raise BudgetExhausted('Persistent active-time ledger is terminal; no new work may start')
            if self._previous_status == 'RUNNING':
                self.uncertain_interrupted_sessions += 1
        self._last = self.clock()
        if not math.isfinite(self._last):
            raise ValueError('Monotonic clock returned a non-finite value')
        if self.exhausted:
            self._save('BUDGET_EXHAUSTED')
            raise BudgetExhausted('Global active-time budget is exhausted; no new work may start')
        self._save('RUNNING')

    @property
    def exhausted(self):
        return self.max_active_hours is not None and self.elapsed_seconds >= self.max_active_hours*3600

    def checkpoint(self):
        if not self.enabled or self._last is None:
            return
        now = self.clock()
        delta = now-self._last
        if not math.isfinite(now) or delta < 0:
            raise ValueError('Monotonic clock decreased or became non-finite')
        self.elapsed_seconds += delta
        self._last = now
        self._save('RUNNING')
        if self.exhausted:
            raise BudgetExhausted('Global active-time budget exhausted')

    def close(self, status):
        if not self.enabled or self._last is None:
            return False
        if status not in {'PAUSED', 'COMPLETED', 'BUDGET_EXHAUSTED'}:
            raise ValueError('Invalid terminal active-time status')
        self.checkpoint_for_close()
        exhausted = self.exhausted
        if exhausted:
            status = 'BUDGET_EXHAUSTED'
        self._save(status)
        self._last = None
        return exhausted

    def checkpoint_for_close(self):
        # Include final active time even when this final update reaches the cap.
        now = self.clock()
        delta = now-self._last
        if not math.isfinite(now) or delta < 0:
            raise ValueError('Monotonic clock decreased or became non-finite')
        self.elapsed_seconds += delta
        self._last = now
