"""Evidence and seed primitives for the prospective regression extension.

This module does not collect data or modify historical experiments.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import time

import numpy as np


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def timed_cases(protocol):
    """Predeclared method/time matrix, shared by collection and verification."""
    primary=set(protocol.get('primary_comparison',['Planned_CCD','Sequential_CCD_GP']))
    return [(method,fraction) for method in protocol['methods'] for fraction in protocol.get('time_fractions',[])
            if protocol.get('all_timed_methods',True) or fraction>=1. or method in primary]


def seed_for(master, dataset_id, split_id, seed_id=0, stream=0):
    """Stable named streams; never depend on method order or Python hash().

    stream 0 is for outer partitions, 1 for optimizer proposals, 2 for model
    randomness and 3 for evaluation order. Corresponding methods share seeds.
    """
    if min(master, split_id, seed_id, stream) < 0:
        raise ValueError('Seed coordinates must be nonnegative')
    identity = np.frombuffer(hashlib.sha256(dataset_id.encode()).digest()[:16], dtype='<u4')
    return int(np.random.SeedSequence([master, *map(int, identity), split_id, seed_id, stream])
               .generate_state(1, dtype=np.uint32)[0])


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(canonical(value)+b'\n')
            stream.flush()
            os.fsync(stream.fileno())
        # Windows indexers/readers can hold a sharing lock very briefly. Keep
        # the old complete file visible, retry only the atomic rename, then
        # fail closed if access does not recover. Never unlink the target.
        for attempt in range(6):
            try:
                os.replace(temporary,path)
                break
            except PermissionError:
                if attempt==5:
                    raise
                time.sleep(.05*2**attempt)
    finally:
        if temporary.exists():
            temporary.unlink()


@contextmanager
def exclusive_run(directory):
    """An OS lock is released on interruption, allowing genuine resumability."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/'.lock').open('a+b') as stream:
        stream.write(b'0'); stream.flush(); stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class RunEvidence:
    """Immutable, identity-bound evaluation records; use inside exclusive_run.

    The runner must replay proposals against saved observations and may skip a
    completed run only after verifying its contract and every saved record.
    """
    def __init__(self, directory, contract, run_key, *, resume=False):
        self.directory = Path(directory)
        self.identity = dict(contract_sha256=digest(contract), run_key=run_key)
        manifest = self.directory/'identity.json'
        if manifest.exists():
            if not resume:
                raise FileExistsError('Existing run requires --resume')
            if json.loads(manifest.read_text()) != self.identity:
                raise ValueError('Resume contract or run identity differs')
        else:
            if self.directory.exists() and any(p.name != '.lock' for p in self.directory.iterdir()):
                raise ValueError('Nonempty run has no verifiable identity')
            atomic_json(manifest, self.identity)

    def write(self, name, payload):
        if not name.replace('_', '').isalnum():
            raise ValueError('Record name must be a plain identifier')
        path = self.directory/(name+'.json')
        record = dict(identity=self.identity, payload=payload, payload_sha256=digest(payload))
        if path.exists():
            if self.read(name) != payload:
                raise ValueError('Refusing to replace a different observation')
            return
        atomic_json(path, record)

    def read(self, name):
        if not name.replace('_', '').isalnum():
            raise ValueError('Record name must be a plain identifier')
        record = json.loads((self.directory/(name+'.json')).read_text())
        if record['identity'] != self.identity or record['payload_sha256'] != digest(record['payload']):
            raise ValueError('Checkpoint observation identity or checksum differs')
        return record['payload']

    def evaluations(self):
        paths = sorted(self.directory.glob('evaluation_*.json'))
        expected = [f'evaluation_{i:06d}.json' for i in range(len(paths))]
        if [p.name for p in paths] != expected:
            raise ValueError('Evaluation checkpoint sequence has gaps')
        return [self.read(p.stem) for p in paths]
