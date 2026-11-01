"""Explicit regression identities and hash-verified local caches.

Offline fixtures have their own names; they never substitute for real datasets.
The initial official-source acquisition is recorded, not falsely described as a
comparison against a pre-existing investigator-approved SHA-256.
"""
from pathlib import Path
import hashlib
import io
import json
import urllib.request

import numpy as np
import pandas as pd
from scipy.io import arff
from sklearn.datasets import fetch_california_housing, load_diabetes, make_friedman1


DATASETS = {
    'california_housing': (20640, 8),
    'concrete': (1030, 8),
    'kin8nm': (8192, 8),
    'power_plant': (9568, 4),
}
FIXTURES = {'diabetes', 'friedman_smoke'}


def _download(url):
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def _official(name, root):
    if name == 'california_housing':
        data = fetch_california_housing(data_home=root/'sklearn_cache', as_frame=True)
        return data.frame, data.target.name, dict(provider='scikit-learn California Housing loader',
            upstream='https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.tgz')
    if name in ('concrete', 'power_plant'):
        identifier = 165 if name == 'concrete' else 294
        metadata_url = f'https://archive.ics.uci.edu/api/dataset?id={identifier}'
        metadata_bytes = _download(metadata_url)
        metadata = json.loads(metadata_bytes)['data']
        if metadata['uci_id'] != identifier or metadata['tasks'] != ['Regression']:
            raise ValueError('Unexpected UCI task identity')
        raw = _download(metadata['data_url'])
        return pd.read_csv(io.BytesIO(raw)), metadata['target_col'][0], dict(
            provider='UCI', dataset_id=identifier, url=metadata['data_url'], doi=metadata['dataset_doi'],
            upstream_sha256=hashlib.sha256(raw).hexdigest(),
            metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest())
    metadata_bytes = _download('https://www.openml.org/api/v1/json/data/189')
    metadata = json.loads(metadata_bytes)['data_set_description']
    if (metadata['name'], str(metadata['version']), metadata['default_target_attribute']) != ('kin8nm', '1', 'y'):
        raise ValueError('Unexpected kin8nm dataset version or target')
    raw = _download(metadata['url'])
    if hashlib.md5(raw).hexdigest() != metadata['md5_checksum']:
        raise ValueError('Official OpenML transport checksum mismatch')
    frame = _arff_frame(raw)
    return frame, 'y', dict(provider='OpenML', dataset_id=189, version=1, url=metadata['url'],
        upstream_sha256=hashlib.sha256(raw).hexdigest(),
        metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest())


def _arff_frame(raw):
    frame = pd.DataFrame(arff.loadarff(io.StringIO(raw.decode('utf-8')))[0])
    # scipy retains the quoted 'y' identifier in the original OpenML file.
    frame.columns = [name[1:-1] if len(name) > 1 and name[0] == name[-1] == "'" else name
                     for name in frame.columns]
    if not frame.columns.is_unique:
        raise ValueError('ARFF identifier normalization creates duplicate columns')
    return frame


def load_dataset(name, cache, *, download=False, fixtures=False):
    root = Path(cache)
    if (root/'sealed'/name/'manifest.json').exists():
        raise ValueError('Reserved sources require development-only access, including cost probes')
    if name in FIXTURES:
        if not fixtures:
            raise ValueError('Synthetic/offline fixtures require explicit fixtures=True')
        if name == 'diabetes':
            data = load_diabetes()
            x, y = data.data, data.target
        else:
            x, y = make_friedman1(n_samples=160, n_features=8, noise=.1, random_state=412)
        return np.asarray(x), np.asarray(y), dict(dataset=name, scientific=False,
            array_sha256=hashlib.sha256(np.column_stack([x, y]).astype('<f8').tobytes()).hexdigest())
    if name not in DATASETS:
        raise ValueError('Unknown regression dataset: '+name)
    csv_path, manifest_path = root/(name+'.csv'), root/(name+'.json')
    if csv_path.exists() != manifest_path.exists():
        raise ValueError('Incomplete dataset cache; refusing to replace it')
    if not csv_path.exists():
        if not download:
            raise FileNotFoundError(f'{name} is not cached; explicitly enable dataset download')
        root.mkdir(parents=True, exist_ok=True)
        frame, target, source = _official(name, root)
        _validate(frame, target, DATASETS[name])
        raw = frame.to_csv(index=False, float_format='%.17g', lineterminator='\n').encode()
        manifest = dict(dataset=name, scientific=True, target=target, shape=list(DATASETS[name]),
            sha256=hashlib.sha256(raw).hexdigest(), source=source,
            acquisition='Official-source first acquisition; SHA-256 frozen for subsequent use')
        with csv_path.open('xb') as stream:
            stream.write(raw)
        with manifest_path.open('x', encoding='utf-8') as stream:
            json.dump(manifest, stream, indent=2)
    manifest = json.loads(manifest_path.read_text())
    raw = csv_path.read_bytes()
    if (manifest['dataset'] != name or manifest['shape'] != list(DATASETS[name])
            or manifest['sha256'] != hashlib.sha256(raw).hexdigest()):
        raise ValueError('Dataset identity, shape or checksum mismatch')
    frame = pd.read_csv(io.BytesIO(raw), float_precision='round_trip')
    _validate(frame, manifest['target'], DATASETS[name])
    return frame.drop(columns=manifest['target']).to_numpy(float), frame[manifest['target']].to_numpy(float), manifest


def _validate(frame, target, shape):
    if not frame.columns.is_unique or target not in frame or frame.shape != (shape[0], shape[1]+1):
        raise ValueError('Dataset schema or row count differs from the declared regression task')
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.unique(frame[target]).size <= 2:
        raise ValueError('Expected complete numeric features and a non-binary regression target')
