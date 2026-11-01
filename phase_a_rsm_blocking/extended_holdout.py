"""Development-only data access and one-way, campaign-bound final release.

This is a pipeline boundary, not an operating-system security boundary against
someone deliberately reading raw files. Raw acquisition is restricted to the
preparation stage; ordinary search code receives DevelopmentData only.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import io
import json
import os
import uuid

import numpy as np
from sklearn.model_selection import train_test_split,GroupShuffleSplit

from extended_common import atomic_json, digest, exclusive_run


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _save_arrays(path, **arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    temporary = path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('xb') as stream:
        stream.write(buffer.getvalue()); stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


@dataclass(frozen=True)
class DevelopmentData:
    x: np.ndarray
    y: np.ndarray
    row_ids: np.ndarray
    directory: Path
    manifest_sha256: str
    metadata: dict


def prepare_holdout(x, y, metadata, directory, *, seed, final_fraction=.2, stratify=False,chronological=False,groups=None):
    """Preparation only: reserve once, before development experiments.

    Prior exposure remains in metadata; preparing files never certifies that
    previously used observations have become untouched external evidence.
    """
    directory = Path(directory)
    x, y = np.asarray(x), np.asarray(y)
    if len(x) != len(y) or x.ndim != 2 or y.ndim != 1 or x.dtype.hasobject or y.dtype.hasobject:
        raise ValueError('Expected non-object feature matrix and one target vector')
    source_hash = metadata.get('sha256', metadata.get('array_sha256'))
    if not source_hash:
        raise ValueError('A frozen source dataset hash is required')
    identity = dict(dataset=metadata['dataset'], source_sha256=source_hash, seed=int(seed),
                    final_fraction=float(final_fraction), stratify=bool(stratify),chronological=bool(chronological), metadata=metadata)
    if groups is not None:
        groups=np.asarray(groups,dtype=np.int64)
        if groups.shape!=(len(y),):
            raise ValueError('Group identities must cover every source observation')
        identity['group_sha256']=hashlib.sha256(groups.tobytes()).hexdigest()
    with exclusive_run(directory):
        manifest_path = directory/'manifest.json'
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text())
            if saved['identity'] != identity:
                raise ValueError('Refusing to resplit or relabel a reserved dataset')
            for name, expected in saved['files'].items():
                if _hash(directory/name) != expected:
                    raise ValueError('Reserved dataset file changed')
            return saved
        if any(p.name != '.lock' for p in directory.iterdir()):
            raise ValueError('Incomplete sealed preparation; refusing to replace it')
        ids = np.arange(len(y))
        if groups is not None:
            if stratify or chronological:
                raise ValueError('Conflicting final split policies')
            dev,final=next(GroupShuffleSplit(n_splits=1,test_size=final_fraction,random_state=seed).split(x,y,groups))
        elif chronological:
            if stratify:
                raise ValueError('A chronological holdout cannot be randomly stratified')
            boundary=int(len(ids)*(1-final_fraction))
            dev,final=ids[:boundary],ids[boundary:]
        else:
            dev, final = train_test_split(ids, test_size=final_fraction, random_state=seed,
                                         stratify=y if stratify else None)
        _save_arrays(directory/'development.npz', x=x[dev], y=y[dev], row_ids=dev)
        _save_arrays(directory/'final.npz', x=x[final], y=y[final], row_ids=final)
        manifest = dict(identity=identity, development_rows=len(dev), final_rows=len(final),
                        files={name:_hash(directory/name) for name in ['development.npz','final.npz']},
                        prepared_at_utc=datetime.now(timezone.utc).isoformat(),
                        exposure_history=metadata.get('prior_use','UNVERIFIED' if metadata.get('scientific') else 'SYNTHETIC_FIXTURE'))
        atomic_json(manifest_path, manifest)
        return manifest


def load_development(directory):
    """Load only development.npz; never deserialize the final payload."""
    directory = Path(directory)
    path = directory/'manifest.json'
    manifest = json.loads(path.read_text())
    if _hash(directory/'development.npz') != manifest['files']['development.npz']:
        raise ValueError('Development dataset changed')
    with np.load(directory/'development.npz', allow_pickle=False) as data:
        arrays = [data[name] for name in ['x','y','row_ids']]
    for a in arrays:
        a.setflags(write=False)
    return DevelopmentData(*arrays, directory, _hash(path), manifest)


def initialize_access_registry(registry_path):
    """Initialize once; a missing half of an existing registry fails closed."""
    registry_path=Path(registry_path)
    identity_path=registry_path.with_name(registry_path.stem+'_identity.json')
    if registry_path.exists()!=identity_path.exists():
        raise ValueError('Persistent exposure registry is incomplete; restore its recorded state')
    if not registry_path.exists():
        identity=uuid.uuid4().hex
        atomic_json(registry_path,{'__registry_id__':identity})
        atomic_json(identity_path,{'registry_id':identity})
    identity=json.loads(identity_path.read_text())['registry_id']
    if json.loads(registry_path.read_text()).get('__registry_id__')!=identity:
        raise ValueError('Persistent exposure registry identity changed')
    return identity


def bind_access_policy(bundle,registry_path):
    """Bind scientific data to one persistent registry across cache locations."""
    path=bundle.directory/'access_policy.json'
    metadata=bundle.metadata['identity']['metadata']
    source=metadata.get('source',{})
    family=dict(provider=source.get('provider','unknown'),
        identity=source.get('uci_id',source.get('dataset_id',metadata['dataset'])),
        version=source.get('version','unversioned'))
    policy=dict(registry_path=str(Path(registry_path).resolve()),source_family_sha256=digest(family))
    binding_path=bundle.directory/'registry_binding.json'
    with exclusive_run(Path(registry_path).parent/(Path(registry_path).stem+'_lock')):
        if path.exists():
            if json.loads(path.read_text())!=policy:
                raise ValueError('Refusing to replace a persistent final-access policy')
            if not Path(registry_path).exists():
                raise ValueError('Persistent exposure registry is missing; it must not be reset')
        identity=initialize_access_registry(registry_path)
        binding=dict(registry_id=identity)
        if binding_path.exists() and json.loads(binding_path.read_text())!=binding:
            raise ValueError('Refusing a replacement exposure registry')
        if not binding_path.exists():
            atomic_json(binding_path,binding)
        if not path.exists():
            atomic_json(path,policy)
    return policy


def _access_registry(bundle):
    policy=bundle.directory/'access_policy.json'
    scientific=bundle.metadata['identity']['metadata'].get('scientific',False)
    if policy.exists():
        p=json.loads(policy.read_text())
        identity_path=Path(p['registry_path']).with_name(Path(p['registry_path']).stem+'_identity.json')
        if not Path(p['registry_path']).exists() or not identity_path.exists():
            raise ValueError('Persistent exposure registry is missing; restore it instead of restarting')
        identity=json.loads(identity_path.read_text())['registry_id']
        if (json.loads((bundle.directory/'registry_binding.json').read_text())['registry_id']!=identity
                or json.loads(Path(p['registry_path']).read_text()).get('__registry_id__')!=identity):
            raise ValueError('Persistent exposure registry identity changed')
        return Path(p['registry_path']),p['source_family_sha256']
    if scientific:
        raise ValueError('Scientific final data requires a persistent access policy')
    return bundle.directory.parent/'final_access_registry.json',bundle.metadata['identity']['source_sha256']


def assert_development_unopened(bundle):
    path,key=_access_registry(bundle)
    if path.exists() and key in json.loads(path.read_text()):
        raise ValueError('Final data was already opened; development revisions require new independent data')


def open_final(bundle, destination, protocol, frozen):
    """Release only after actual frozen evidence passes; bind future resume.

    Opening a final outcome consumes this source dataset for future independent
    campaigns in the same registry, even if a different split is later made.
    """
    if protocol.get('mode') == 'pilot':
        raise ValueError('A real-data pilot cannot open final outcomes')
    if protocol.get('mode') not in {'smoke','full'}:
        raise ValueError('Final release requires a frozen full campaign')
    if protocol['mode']=='smoke' and bundle.metadata['identity']['metadata'].get('scientific'):
        raise ValueError('Synthetic smoke mode cannot release real scientific final data')
    destination = Path(destination)
    actual = json.loads((destination/'frozen_selections.json').read_text())
    declared = json.loads((destination/'measurement_contract.json').read_text())['protocol']
    if actual != frozen or declared != protocol:
        raise ValueError('Final release differs from the persisted campaign freeze')
    # Import here to avoid coupling the development loader to model code.
    from extended_final import verify_gate
    verify_gate(destination, protocol, frozen)
    if protocol['mode']=='full':
        readiness=json.loads((destination/'readiness.json').read_text())
        if (readiness.get('status')!='READY_FOR_FINAL_RELEASE' or readiness.get('protocol_sha256')!=digest(protocol)
                or readiness.get('freeze_sha256')!=digest(frozen)):
            raise ValueError('Final-stage readiness checks have not passed')
        required={'response_analysis.json','planning_report.json','model_manifest.json','timing_summary.json',
                  'simulation_validation.json','environment_verification.json'}
        if not required.issubset(readiness.get('verified_artifacts',{})):
            raise ValueError('Missing mandatory pre-final verification')
        for name,expected in readiness['verified_artifacts'].items():
            if Path(name).is_absolute() or '..' in Path(name).parts or _hash(destination/name)!=expected:
                raise ValueError('Pre-final verification evidence changed')
    directory = bundle.directory
    if _hash(directory/'manifest.json') != bundle.manifest_sha256:
        raise ValueError('Holdout manifest changed')
    manifest = json.loads((directory/'manifest.json').read_text())
    name = manifest['identity']['dataset']
    if protocol.get('holdout_manifests',{}).get(name) != bundle.manifest_sha256:
        raise ValueError('Final dataset is not bound to this protocol')
    if manifest['identity']['metadata'].get('scientific'):
        policy=json.loads((directory/'access_policy.json').read_text())
        if digest(policy)!=protocol['datasets'][name].get('access_policy_sha256'):
            raise ValueError('Final-access registry is not bound to this campaign')
    if _hash(directory/'final.npz') != manifest['files']['final.npz']:
        raise ValueError('Final dataset changed')
    receipt = dict(protocol_sha256=digest(protocol), freeze_sha256=digest(frozen),
                   manifest_sha256=bundle.manifest_sha256,
                   campaign_directory=str(destination.resolve()))
    registry_path,key = _access_registry(bundle)
    # A shared registry prevents bypass by preparing another split/subdirectory.
    with exclusive_run(registry_path.parent/(registry_path.stem+'_lock')):
        registry = json.loads(registry_path.read_text()) if registry_path.exists() else {}
        previous = registry.get(key)
        if previous and previous['receipt'] != receipt:
            raise ValueError('This source dataset was already opened by another frozen campaign')
        if not previous:
            registry[key] = dict(receipt=receipt, opened_at_utc=datetime.now(timezone.utc).isoformat())
            atomic_json(registry_path, registry)
        atomic_json(destination/'final_access'/f'{name}.json',registry[key])
        # Recording access before deserialization is conservative if interrupted.
        with np.load(directory/'final.npz',allow_pickle=False) as data:
            arrays = [data[k] for k in ['x','y','row_ids']]
    for a in arrays:
        a.setflags(write=False)
    return tuple(arrays)
