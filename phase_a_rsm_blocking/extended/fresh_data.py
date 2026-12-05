"""One-time UCI source reservation and development-only search-pool access."""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd

from extended.common import atomic_json, digest
from extended.holdout import (prepare_holdout, load_development, bind_access_policy,
                              assert_development_unopened, initialize_access_registry)
from src.datasets_registry import _download


_TASKS = {
    'abalone': dict(uci_id=1, target='Rings', task='regression', rows=4177, columns=9),
    'bike_sharing': dict(uci_id=275, target='cnt', task='regression', rows=17379,
                         columns=17),
    'qsar_biodegradation': dict(uci_id=254, target='class', task='classification',
                                rows=1055, columns=42),
    'magic_gamma_telescope': dict(uci_id=159, target='class', task='classification',
                                  rows=19020, columns=11),
}
_UCI_ARCHIVES = {
    'abalone': 'https://archive.ics.uci.edu/static/public/1/abalone.zip',
    'bike_sharing': 'https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip',
    'qsar_biodegradation': 'https://archive.ics.uci.edu/static/public/254/qsar+biodegradation.zip',
    'magic_gamma_telescope': 'https://archive.ics.uci.edu/static/public/159/magic+gamma+telescope.zip',
}


def _archive_member(raw, filename):
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            matches = [p for p in archive.namelist() if p.rsplit('/',1)[-1].lower() == filename.lower()]
            if len(matches) != 1:
                raise ValueError(f'Official UCI archive must contain one {filename}')
            return archive.read(matches[0])
    except zipfile.BadZipFile:
        return raw


def _read_source(name, raw):
    if name == 'abalone':
        raw = _archive_member(raw, 'abalone.data')
        names = ['Sex','Length','Diameter','Height','Whole_weight','Shucked_weight',
                 'Viscera_weight','Shell_weight','Rings']
        frame = pd.read_csv(io.BytesIO(raw))
        return frame if list(frame.columns) == names else pd.read_csv(io.BytesIO(raw), header=None, names=names)
    if name == 'bike_sharing':
        raw = _archive_member(raw, 'hour.csv')
        return pd.read_csv(io.BytesIO(raw))
    if name == 'magic_gamma_telescope':
        raw = _archive_member(raw, 'magic04.data')
        names = ['fLength','fWidth','fSize','fConc','fConc1',
                 'fAsym','fM3Long','fM3Trans','fAlpha','fDist','class']
        frame = pd.read_csv(io.BytesIO(raw))
        return frame if list(frame.columns) == names else pd.read_csv(io.BytesIO(raw), header=None, names=names)
    raw = _archive_member(raw, 'biodeg.csv')
    return pd.read_csv(io.BytesIO(raw), sep=';', header=None)


def _acquire(name):
    spec = _TASKS[name]
    raw = _download(_UCI_ARCHIVES[name])
    frame = _read_source(name, raw)
    return frame, dict(provider='UCI', uci_id=spec['uci_id'], version='unversioned',
        url=_UCI_ARCHIVES[name], file={'abalone':'abalone.data','bike_sharing':'hour.csv',
            'qsar_biodegradation':'biodeg.csv','magic_gamma_telescope':'magic04.data'}[name],
        upstream_sha256=hashlib.sha256(raw).hexdigest(),
        source_role='official UCI distribution archive', archive_bytes=raw)


def _validate_and_encode(name, frame):
    spec = _TASKS[name]
    if frame.shape != (spec['rows'], spec['columns']):
        raise ValueError(f'Official {name} row/column count differs from the declared UCI release')
    if frame.isna().any().any():
        raise ValueError('Missing source values require a frozen preprocessing policy')
    if name == 'abalone':
        expected = ['Sex','Length','Diameter','Height','Whole_weight','Shucked_weight',
                    'Viscera_weight','Shell_weight','Rings']
        if list(frame.columns) != expected or set(frame.Sex.unique()) != {'M','F','I'}:
            raise ValueError('Abalone field schema or category values differ from UCI')
        features = expected[:-1]
        x = frame[features].astype(str).to_numpy(dtype=str)
        y = pd.to_numeric(frame.Rings, errors='raise').to_numpy(dtype=np.int64)
        categorical = [0]
        chronological = False
    elif name == 'bike_sharing':
        required = {'instant','dteday','hr','casual','registered','cnt'}
        if not required.issubset(frame.columns):
            raise ValueError('Bike Sharing hourly file is missing required columns')
        # The date and hour preserve temporal identity; index and target components leak outcomes.
        excluded = {'instant','casual','registered','cnt'}
        features = [c for c in frame.columns if c not in excluded]
        hours = pd.to_numeric(frame['hr'], errors='raise')
        time = pd.to_datetime(frame['dteday'], errors='raise') + pd.to_timedelta(hours, unit='h')
        if not time.is_monotonic_increasing or time.duplicated().any():
            raise ValueError('Bike Sharing hourly records must be unique and chronologically ordered')
        xframe = frame[features].copy()
        xframe['dteday'] = time.map(pd.Timestamp.toordinal)
        x = xframe.to_numpy(dtype=np.float64)
        y = pd.to_numeric(frame.cnt, errors='raise').to_numpy(dtype=np.float64)
        categorical = []
        chronological = True
        if len(np.unique(x,axis=0)) != len(x):
            raise ValueError('Duplicate Bike Sharing feature rows need source-specific temporal grouping')
    elif name == 'magic_gamma_telescope':
        expected = ['fLength','fWidth','fSize','fConc','fConc1',
                    'fAsym','fM3Long','fM3Trans','fAlpha','fDist','class']
        if list(frame.columns) != expected:
            raise ValueError('MAGIC Gamma Telescope field schema differs from UCI')
        target = frame['class'].astype(str).str.strip()
        if set(target.unique()) != {'g','h'}:
            raise ValueError('MAGIC Gamma Telescope class labels differ from official g/h values')
        features = expected[:-1]
        x = frame[features].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
        y = target.map({'h':0,'g':1}).to_numpy(dtype=np.int64)
        categorical = []
        chronological = False
    else:
        if frame.shape[1] != 42 or str(frame.iloc[:,-1].name) not in ('41','class'):
            raise ValueError('QSAR source must contain 41 descriptors and one class field')
        target = frame.iloc[:,-1].astype(str).str.strip()
        if set(target.unique()) != {'RB','NRB'}:
            raise ValueError('QSAR class labels differ from official RB/NRB values')
        features = [f'descriptor_{i:02d}' for i in range(41)]
        x = frame.iloc[:,:41].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
        y = target.map({'NRB':0,'RB':1}).to_numpy(dtype=np.int64)
        categorical = []
        chronological = False
    numeric = x[:,1:].astype(float) if name == 'abalone' else x.astype(float)
    if x.ndim != 2 or y.ndim != 1 or not np.isfinite(numeric).all() or not np.isfinite(y.astype(float)).all():
        raise ValueError('Source contains invalid feature or target values')
    return x, y, dict(features=features, categorical_features=categorical,
        group_columns=list(range(x.shape[1])) if not chronological else [],
        task=spec['task'], split_policy='chronological_final' if chronological else 'random_final',
        chronological=chronological, stratify=spec['task']=='classification')


def _family_key(name):
    return digest(dict(provider='UCI', identity=_TASKS[name]['uci_id'], version='unversioned'))


def _verify_registry(registry, name):
    path = Path(registry)
    identity = path.with_name(path.stem+'_identity.json')
    if not path.exists() or not identity.exists():
        raise ValueError('Persistent prospective final-access registry is missing; restore its recorded state')
    registry_id = json.loads(identity.read_text())['registry_id']
    payload = json.loads(path.read_text())
    if payload.get('__registry_id__') != registry_id:
        raise ValueError('Persistent exposure registry identity changed')
    if _family_key(name) in payload:
        raise ValueError('This UCI source family was already opened; it cannot be called fresh')


def _raw_cache(cache, name, download):
    directory = Path(cache)/'sources'
    csv_path, manifest_path = directory/(name+'.csv'), directory/(name+'.json')
    source_path = directory/(name+'.source')
    if csv_path.exists() != manifest_path.exists() or (source_path.exists() and not csv_path.exists()):
        raise ValueError('Incomplete source snapshot; restore or investigate it before preparation')
    if csv_path.exists():
        manifest = json.loads(manifest_path.read_text())
        manifest = _verify_source_snapshot(directory, name, manifest)
        raw = csv_path.read_bytes()
        frame = pd.read_csv(io.BytesIO(raw), dtype=str)
        return frame, manifest['source'], manifest
    if not download:
        raise FileNotFoundError(f'Explicit preparation download required for {name}')
    frame, source = _acquire(name)
    archive_bytes = source.pop('archive_bytes', None)
    # Keep a byte-stable local source snapshot and provenance without labeling it as a verified upstream checksum.
    raw = frame.to_csv(index=False, lineterminator='\n').encode('utf-8')
    directory.mkdir(parents=True, exist_ok=True)
    if archive_bytes is not None:
        with source_path.open('xb') as stream:
            stream.write(archive_bytes)
    with csv_path.open('xb') as stream:
        stream.write(raw)
    manifest = dict(dataset=name, source=source, snapshot_sha256=hashlib.sha256(raw).hexdigest(),
        source_artifact=source_path.name if archive_bytes is not None else None,
        source_artifact_sha256=hashlib.sha256(archive_bytes).hexdigest() if archive_bytes is not None else None,
        snapshot_format='CSV serialization of parsed official source; upstream hash refers to downloaded bytes')
    atomic_json(manifest_path, manifest)
    # Reload from the exact persisted snapshot so preparation is bound to cached evidence.
    return pd.read_csv(io.BytesIO(raw), dtype=str), source, manifest


def _verify_source_snapshot(directory, name, manifest=None):
    """Verify both the parsed source snapshot and its immutable provenance."""
    directory = Path(directory)
    manifest = manifest if manifest is not None else json.loads((directory/(name+'.json')).read_text())
    if manifest.get('dataset') != name or not isinstance(manifest.get('source'), dict):
        raise ValueError('Source provenance manifest identity changed')
    snapshot_hash = manifest.get('snapshot_sha256')
    if not isinstance(snapshot_hash, str) or len(snapshot_hash) != 64:
        raise ValueError('Source provenance manifest has no valid snapshot hash')
    raw = (directory/(name+'.csv')).read_bytes()
    if hashlib.sha256(raw).hexdigest() != snapshot_hash:
        raise ValueError('Source snapshot identity or checksum changed')
    artifact_name = manifest.get('source_artifact')
    artifact_hash = manifest.get('source_artifact_sha256')
    if bool(artifact_name) != bool(artifact_hash):
        raise ValueError('Source archive provenance is incomplete')
    if artifact_name:
        if Path(artifact_name).name != artifact_name:
            raise ValueError('Source archive path is invalid')
        artifact = directory/artifact_name
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != artifact_hash:
            raise ValueError('Original source archive changed')
    return manifest


def _reservation_status(cache, name):
    outer = Path(cache)/'sealed'/name
    inner = Path(cache)/'search'/name
    paths = [outer/'manifest.json', inner/'manifest.json']
    exists = [p.exists() for p in paths]
    if any(exists) and not all(exists):
        raise ValueError('Incomplete nested reservation; recovery is required, no resplit is permitted')
    return outer, inner, all(exists)


def _validate_reservations(outer, inner, registry):
    manifests = [json.loads((path/'manifest.json').read_text()) for path in (outer,inner)]
    for directory, manifest in zip((outer,inner),manifests):
        for filename, expected in manifest['files'].items():
            if hashlib.sha256((directory/filename).read_bytes()).hexdigest() != expected:
                raise ValueError('Reserved dataset file changed')
        policy = json.loads((directory/'access_policy.json').read_text())
        binding = json.loads((directory/'registry_binding.json').read_text())
        registry_path = Path(policy['registry_path'])
        identity_path = registry_path.with_name(registry_path.stem+'_identity.json')
        if registry_path.resolve() != Path(registry).resolve() or not registry_path.exists() or not identity_path.exists():
            raise ValueError('Reservation is linked to a different persistent access registry')
        identity = json.loads(identity_path.read_text())['registry_id']
        if binding.get('registry_id') != identity or json.loads(registry_path.read_text()).get('__registry_id__') != identity:
            raise ValueError('Persistent exposure registry identity changed')
        dataset = manifest['identity']['dataset']
        if dataset not in _TASKS or policy.get('source_family_sha256') != _family_key(dataset):
            raise ValueError('Reservation source-family binding changed')
        metadata = manifest['identity'].get('metadata', {})
        if (metadata.get('dataset') != dataset or
                metadata.get('source_manifest_sha256') is None or
                metadata.get('source_snapshot_sha256') != metadata.get('sha256')):
            raise ValueError('Reservation source provenance binding changed')
        if _family_key(dataset) in json.loads(registry_path.read_text()):
            raise ValueError('Final data was already opened; development revisions require new independent data')
    outer_hash = hashlib.sha256((outer/'manifest.json').read_bytes()).hexdigest()
    if manifests[1]['identity']['metadata'].get('parent_manifest_sha256') != outer_hash:
        raise ValueError('Search-pool manifest is not linked to the outer reservation')
    return [manifest['identity']['metadata'] for manifest in manifests]


def _verify_source_binding(metadata, source_manifest):
    if (metadata.get('source_manifest_sha256') != digest(source_manifest) or
            metadata.get('source_snapshot_sha256') != source_manifest.get('snapshot_sha256') or
            metadata.get('sha256') != source_manifest.get('snapshot_sha256')):
        raise ValueError('Reservation is not bound to the current source provenance manifest')


def _verify_reservation_access(directory, manifest, registry, name):
    policy = json.loads((directory/'access_policy.json').read_text())
    binding = json.loads((directory/'registry_binding.json').read_text())
    registry_path = Path(policy['registry_path'])
    identity_path = registry_path.with_name(registry_path.stem+'_identity.json')
    if (registry_path.resolve() != Path(registry).resolve() or not registry_path.exists()
            or not identity_path.exists()):
        raise ValueError('Reservation is linked to a different persistent access registry')
    registry_id = json.loads(identity_path.read_text())['registry_id']
    registry_payload = json.loads(registry_path.read_text())
    if (binding.get('registry_id') != registry_id or
            registry_payload.get('__registry_id__') != registry_id):
        raise ValueError('Persistent exposure registry identity changed')
    if policy.get('source_family_sha256') != _family_key(name):
        raise ValueError('Reservation source-family binding changed')
    if manifest.get('identity', {}).get('dataset') != name:
        raise ValueError('Reservation dataset identity changed')
    if _family_key(name) in registry_payload:
        raise ValueError('Final data was already opened; development revisions require new independent data')


def prepare_task(name, cache, registry, *, download=False):
    """Reserve the outer final 20% and inner main-assessment 20%; return metadata only."""
    if name not in _TASKS:
        raise ValueError('Unknown prospective UCI task: '+str(name))
    outer, inner, complete = _reservation_status(cache, name)
    if complete:
        _verify_registry(registry, name)
        manifest = _verify_source_snapshot(Path(cache)/'sources', name)
        reservation_metadata = _validate_reservations(outer, inner, registry)
        for metadata in reservation_metadata:
            _verify_source_binding(metadata, manifest)
        return manifest
    _verify_registry(registry, name)
    frame, source, source_manifest = _raw_cache(cache, name, download)
    x, y, schema = _validate_and_encode(name, frame)
    audit_path = ('output/research_extension/source_exposure_audit_addendum_magic.json'
                  if name == 'magic_gamma_telescope'
                  else 'output/research_extension/source_exposure_audit.json')
    metadata = dict(dataset=name, scientific=True, source=source, sha256=source_manifest['snapshot_sha256'],
        source_manifest_sha256=digest(source_manifest), source_snapshot_sha256=source_manifest['snapshot_sha256'],
        prior_use='No prior source-family exposure found in the project-local audit; reserved before this pipeline pilot',
        prior_use_audit=audit_path,
        **schema)
    # Exact-feature groups stay together for non-temporal tasks at both reservation levels.
    groups = np.unique(x, axis=0, return_inverse=True)[1] if not schema['chronological'] else None
    outer_manifest = prepare_holdout(x, y, metadata, outer, seed=20261117, final_fraction=.2,
        stratify=schema['stratify'] and groups is None, chronological=schema['chronological'], groups=groups)
    outer_bundle = load_development(outer)
    outer_hash = hashlib.sha256((outer/'manifest.json').read_bytes()).hexdigest()
    inner_metadata = dict(metadata, parent_manifest_sha256=outer_hash)
    inner_groups = np.unique(outer_bundle.x, axis=0, return_inverse=True)[1] if not schema['chronological'] else None
    prepare_holdout(outer_bundle.x, outer_bundle.y, inner_metadata, inner, seed=20261118,
        final_fraction=.2, stratify=schema['stratify'] and inner_groups is None,
        chronological=schema['chronological'], groups=inner_groups)
    for directory in (outer, inner):
        bundle = load_development(directory)
        bind_access_policy(bundle, registry)
        assert_development_unopened(bundle)
    _validate_reservations(outer, inner, registry)
    return source_manifest


def load_search_pool(name, cache, registry):
    """Return only the inner development search pool; never read held-out arrays."""
    if name not in _TASKS:
        raise ValueError('Unknown prospective UCI task: '+str(name))
    outer, inner, complete = _reservation_status(cache, name)
    if not complete:
        raise ValueError('Task reservations are incomplete; run designated preparation first')
    source_manifest_path = Path(cache)/'sources'/(name+'.json')
    source_manifest = _verify_source_snapshot(source_manifest_path.parent, name)
    # Verify links, checksums, and access state from metadata before opening only search/development.npz.
    outer_manifest = json.loads((outer/'manifest.json').read_text())
    inner_manifest = json.loads((inner/'manifest.json').read_text())
    for directory, manifest in ((outer,outer_manifest),(inner,inner_manifest)):
        for filename, expected in manifest['files'].items():
            path = directory/filename
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError('Reserved dataset file changed')
        _verify_reservation_access(directory, manifest, registry, name)
        _verify_source_binding(manifest['identity'].get('metadata', {}), source_manifest)
    if inner_manifest['identity']['metadata'].get('parent_manifest_sha256') != hashlib.sha256((outer/'manifest.json').read_bytes()).hexdigest():
        raise ValueError('Search-pool reservation is not linked to its outer manifest')
    bundle = load_development(inner)
    assert_development_unopened(bundle)
    return bundle
