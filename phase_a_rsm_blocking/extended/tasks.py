"""Explicit prospective tasks; raw acquisition is preparation-only.

Legacy regression sources retain their recorded prior development use. The new
Airfoil task supplies a regression benchmark not used in those earlier pilots.
"""
from pathlib import Path
import hashlib
import io
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from src.datasets_registry import load_dataset, DATASETS, FIXTURES, _download
from extended.common import atomic_json

NEW_TASKS = {
    'spambase':dict(task='classification',shape=[4601,57],target='Class',uci_id=94),
    'bank_marketing':dict(task='classification',shape=[41188,20],target='y',uci_id=222),
    'airfoil':dict(task='regression',shape=[1503,5],target='scaled-sound-pressure',uci_id=291,group_columns=[1,2,3,4]),
}
TASKS={**{name:dict(task='regression') for name in DATASETS},**NEW_TASKS}


def group_ids(x,task):
    columns=task.get('group_columns')
    return np.unique(np.asarray(x)[:,columns],axis=0,return_inverse=True)[1] if columns else None


def _nested_file(raw,name):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        for path in archive.namelist():
            if path.split('/')[-1]==name:
                return archive.read(path)
        for path in archive.namelist():
            if path.endswith('.zip'):
                try:
                    return _nested_file(archive.read(path),name)
                except FileNotFoundError:
                    pass
    raise FileNotFoundError(name)


def _acquire(name):
    schema=NEW_TASKS[name]
    if name=='bank_marketing':
        url='https://archive.ics.uci.edu/static/public/222/bank+marketing.zip'
        raw=_download(url)
        csv=_nested_file(raw,'bank-additional-full.csv')
        return pd.read_csv(io.BytesIO(csv),sep=';'),dict(provider='UCI',uci_id=222,
            url=url,file='bank-additional-full.csv',upstream_sha256=hashlib.sha256(raw).hexdigest(),
            temporal_order='original chronological row order retained')
    meta_raw=_download(f'https://archive.ics.uci.edu/api/dataset?id={schema["uci_id"]}')
    metadata=json.loads(meta_raw)['data']
    if metadata['uci_id']!=schema['uci_id'] or schema['target'] not in metadata['target_col']:
        raise ValueError('Unexpected official task identity')
    raw=_download(metadata['data_url'])
    return pd.read_csv(io.BytesIO(raw)),dict(provider='UCI',uci_id=schema['uci_id'],
        url=metadata['data_url'],doi=metadata['dataset_doi'],
        upstream_sha256=hashlib.sha256(raw).hexdigest(),metadata_sha256=hashlib.sha256(meta_raw).hexdigest())


def load_task(name, cache, *, download=False, fixtures=False):
    root=Path(cache)
    if (root/'sealed'/name/'manifest.json').exists():
        raise ValueError('Reserved sources must use the development-only loader')
    if name=='classification_smoke':
        if not fixtures:
            raise ValueError('Offline classification fixture requires explicit fixtures=True')
        x,y=make_classification(n_samples=160,n_features=8,n_informative=5,random_state=412)
        return x,y,dict(dataset=name,scientific=False,task='classification',categorical_features=[],
            array_sha256=hashlib.sha256(np.column_stack([x,y]).tobytes()).hexdigest(),prior_use='SYNTHETIC_FIXTURE')
    if name in DATASETS or name in FIXTURES:
        x,y,metadata=load_dataset(name,cache,download=download,fixtures=fixtures)
        return x,y,dict(metadata,task='regression',categorical_features=[],
            prior_use='PRIOR_DEVELOPMENT_USE_OR_HISTORICAL_EXPOSURE' if metadata.get('scientific') else 'SYNTHETIC_FIXTURE')
    if name not in NEW_TASKS:
        raise ValueError('Unknown prospective task: '+name)
    schema=NEW_TASKS[name]
    csv_path,manifest_path=root/(name+'.csv'),root/(name+'.json')
    if csv_path.exists()!=manifest_path.exists():
        raise ValueError('Incomplete task cache; refusing to overwrite')
    if not csv_path.exists():
        if not download:
            raise FileNotFoundError('Run explicit preparation before experiments: '+name)
        frame,source=_acquire(name)
        if frame.shape!=(schema['shape'][0],schema['shape'][1]+1) or schema['target'] not in frame:
            raise ValueError('Official task shape differs from declared file/version')
        exclusions=[]
        if name=='bank_marketing':
            frame=frame.drop(columns=['duration'])
            frame['y']=frame.y.map({'no':0,'yes':1})
            exclusions=['duration: unavailable before contact']
        features=[c for c in frame if c!=schema['target']]
        categorical=[i for i,c in enumerate(features) if not pd.api.types.is_numeric_dtype(frame[c])]
        if frame.isna().any().any():
            raise ValueError('Missing values require a declared fold-local policy')
        if schema['task']=='classification' and set(frame[schema['target']].unique())!={0,1}:
            raise ValueError('Expected the declared binary classification target')
        raw=frame.to_csv(index=False,float_format='%.17g',lineterminator='\n').encode()
        manifest=dict(dataset=name,scientific=True,task=schema['task'],target=schema['target'],
            group_columns=schema.get('group_columns',[]),
            features=features,categorical_features=categorical,excluded_features=exclusions,
            sha256=hashlib.sha256(raw).hexdigest(),shape=[len(frame),len(features)],source=source,
            prior_use='NEW_TO_THIS_PIPELINE; reserved before any local pilot',
            split_policy='chronological_final' if name=='bank_marketing' else 'random_final')
        root.mkdir(parents=True,exist_ok=True)
        with csv_path.open('xb') as stream:
            stream.write(raw)
        atomic_json(manifest_path,manifest)
    manifest=json.loads(manifest_path.read_text())
    raw=csv_path.read_bytes()
    if manifest['dataset']!=name or hashlib.sha256(raw).hexdigest()!=manifest['sha256']:
        raise ValueError('Task cache identity or checksum changed')
    frame=pd.read_csv(io.BytesIO(raw),float_precision='round_trip')
    x=frame[manifest['features']].to_numpy(dtype=str if manifest['categorical_features'] else float)
    y=frame[manifest['target']].to_numpy(dtype=int if schema['task']=='classification' else float)
    return x,y,manifest
