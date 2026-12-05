import hashlib
import json
import tempfile
import unittest
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from extended.fresh_data import prepare_task, load_search_pool
from extended.holdout import initialize_access_registry
from extended.common import digest


def frame_for(name):
    if name == 'abalone':
        n=4177; i=np.arange(n)
        return pd.DataFrame({'Sex':np.array(['M','F','I'])[i%3],
            'Length':i%17, 'Diameter':i%11,'Height':i%7, 'Whole_weight':i%19,
            'Shucked_weight':i%13, 'Viscera_weight':i%9,'Shell_weight':i%5, 'Rings':i%29+1})
    if name == 'qsar_biodegradation':
        n=1055; i=np.arange(n)
        return pd.DataFrame({f'f{j}':i% (j+2) for j in range(41)} | {'class':np.where(i%2,'RB','NRB')})
    if name == 'magic_gamma_telescope':
        n=19020; i=np.arange(n)
        cols=['fLength','fWidth','fSize','fConc','fConc1',
              'fAsym','fM3Long','fM3Trans','fAlpha','fDist']
        return pd.DataFrame({c:(i%(idx+7)).astype(float)+0.1*idx for idx,c in enumerate(cols)}
                            | {'class':np.where(i%3,'g','h')})
    n=17379; dates = pd.date_range('2011-01-01', periods=n, freq='h')
    return pd.DataFrame({'instant':np.arange(1,n+1), 'dteday':dates.strftime('%Y-%m-%d'),
        'season':1,'yr':0,'mnth':dates.month,'hr':dates.hour,'holiday':0,'weekday':dates.dayofweek,
        'workingday':1,'weathersit':1,'temp':.5,'atemp':.5,'hum':.5,'windspeed':.2,
        'casual':np.arange(n)%5,'registered':np.arange(n)%17,'cnt':np.arange(n)%21})


class FreshDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cache = self.root/'data'/'regression_suite'
        self.registry = self.root/'data'/'prospective_final_access.json'
        initialize_access_registry(self.registry)
        self.frames = {name:frame_for(name) for name in ('abalone','bike_sharing','qsar_biodegradation','magic_gamma_telescope')}

    def tearDown(self):
        self.temp.cleanup()

    def acquire(self, name):
        frame = self.frames[name]
        return frame, {'provider':'UCI','uci_id':{'abalone':1,'bike_sharing':275,'qsar_biodegradation':254,'magic_gamma_telescope':159}[name],
            'version':'unversioned','url':'https://archive.ics.uci.edu/test-fixture',
            'upstream_sha256':hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()}

    def prepare(self, name):
        with patch('extended.fresh_data._acquire', side_effect=lambda n:self.acquire(n)):
            return prepare_task(name,self.cache,self.registry,download=True)

    def test_all_supported_tasks_prepare_and_load_search_only(self):
        for name in ('abalone','bike_sharing','qsar_biodegradation','magic_gamma_telescope'):
            with self.subTest(name=name):
                meta=self.prepare(name)
                bundle=load_search_pool(name,self.cache,self.registry)
                self.assertEqual(bundle.metadata['identity']['metadata']['dataset'],name)
                self.assertEqual(meta['source']['uci_id'],{'abalone':1,'bike_sharing':275,'qsar_biodegradation':254,'magic_gamma_telescope':159}[name])
                self.assertTrue(bundle.x.shape[0] > 0)
                self.assertFalse(bundle.x.flags.writeable)
                if name == 'abalone':
                    self.assertEqual(bundle.x.dtype.kind,'U')
                    self.assertIn(0,bundle.metadata['identity']['metadata']['categorical_features'])
                if name == 'bike_sharing':
                    self.assertEqual(bundle.metadata['identity']['metadata']['split_policy'],'chronological_final')
                    self.assertEqual(bundle.x.shape[1],13)
                    self.assertFalse({'casual','registered','instant'} & set(bundle.metadata['identity']['metadata']['features']))
                    self.assertTrue(np.all(np.diff(bundle.row_ids)>0))
                if name == 'qsar_biodegradation':
                    self.assertEqual(bundle.y.dtype.kind,'i')
                    self.assertEqual(bundle.x.shape[1],41)
                if name == 'magic_gamma_telescope':
                    self.assertEqual(bundle.y.dtype.kind,'i')
                    self.assertEqual(bundle.x.shape[1],10)
                    self.assertEqual(bundle.metadata['identity']['metadata']['prior_use_audit'],
                                     'output/research_extension/source_exposure_audit_addendum_magic.json')

    def test_search_loader_never_deserializes_reserved_or_outer_arrays(self):
        self.prepare('abalone')
        real_load=np.load
        def guarded(path,*args,**kwargs):
            if Path(path).name != 'development.npz' or 'search' not in str(path):
                raise AssertionError(f'forbidden array load: {path}')
            return real_load(path,*args,**kwargs)
        with patch('extended.fresh_data.np.load',side_effect=guarded), patch('extended.holdout.np.load',side_effect=guarded):
            bundle=load_search_pool('abalone',self.cache,self.registry)
        self.assertGreater(len(bundle.y),0)

    def test_search_pool_is_idempotent_and_incomplete_reservation_fails_closed(self):
        first=self.prepare('qsar_biodegradation')
        def no_arrays(*args,**kwargs):
            raise AssertionError('idempotent preparation must not deserialize reserved arrays')
        with (patch('extended.fresh_data._acquire',side_effect=AssertionError('must not reacquire')),
              patch('extended.fresh_data.pd.read_csv',side_effect=AssertionError('idempotent preparation must not parse source data')),
              patch('extended.fresh_data.np.load',side_effect=no_arrays),
              patch('extended.holdout.np.load',side_effect=no_arrays)):
            again=prepare_task('qsar_biodegradation',self.cache,self.registry,download=True)
        self.assertEqual(first,again)
        self.assertEqual(first['source']['upstream_sha256'],again['source']['upstream_sha256'])
        path=self.cache/'search'/'qsar_biodegradation'/'development.npz'
        path.write_bytes(path.read_bytes()+b'corrupt')
        with self.assertRaisesRegex(ValueError,'changed'):
            load_search_pool('qsar_biodegradation',self.cache,self.registry)

    def test_idempotent_prepare_checks_source_binding_on_both_manifests(self):
        self.prepare('abalone')
        outer_path=self.cache/'sealed'/'abalone'/'manifest.json'
        inner_path=self.cache/'search'/'abalone'/'manifest.json'
        original_outer=outer_path.read_text()
        original_inner=inner_path.read_text()

        outer=json.loads(original_outer)
        outer['identity']['metadata']['source_manifest_sha256']='0'*64
        outer_path.write_text(json.dumps(outer))
        inner=json.loads(original_inner)
        inner['identity']['metadata']['parent_manifest_sha256']=hashlib.sha256(outer_path.read_bytes()).hexdigest()
        inner_path.write_text(json.dumps(inner))
        with self.assertRaisesRegex(ValueError,'provenance manifest'):
            prepare_task('abalone',self.cache,self.registry)

        outer_path.write_text(original_outer)
        inner=json.loads(original_inner)
        inner['identity']['metadata']['source_manifest_sha256']='0'*64
        inner['identity']['metadata']['parent_manifest_sha256']=hashlib.sha256(outer_path.read_bytes()).hexdigest()
        inner_path.write_text(json.dumps(inner))
        with self.assertRaisesRegex(ValueError,'provenance manifest'):
            prepare_task('abalone',self.cache,self.registry)

    def test_source_provenance_and_source_family_bindings_are_verified(self):
        self.prepare('abalone')
        source_manifest=self.cache/'sources'/'abalone.json'
        original_source_manifest=source_manifest.read_text()
        manifest=json.loads(source_manifest.read_text())
        manifest['source']['upstream_sha256']='0'*64
        source_manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError,'provenance manifest'):
            load_search_pool('abalone',self.cache,self.registry)

        # Restore the source manifest, then independently corrupt its reservation policy.
        source_manifest.write_text(original_source_manifest)
        inner=self.cache/'search'/'abalone'
        policy_path=inner/'access_policy.json'
        policy=json.loads(policy_path.read_text());policy['source_family_sha256']='f'*64
        policy_path.write_text(json.dumps(policy))
        with self.assertRaisesRegex(ValueError,'source-family'):
            load_search_pool('abalone',self.cache,self.registry)

    def test_original_zip_bytes_are_preserved_and_members_are_parsed(self):
        frame=self.frames['abalone']
        payload=frame.to_csv(index=False,header=False).encode()
        archive_buffer=io.BytesIO()
        with zipfile.ZipFile(archive_buffer,'w') as archive:
            archive.writestr('abalone.data',payload)
        archive_bytes=archive_buffer.getvalue()
        import extended.fresh_data as fresh
        self.assertEqual(fresh._archive_member(archive_bytes,'abalone.data'),payload)
        source=dict(provider='UCI',uci_id=1,version='unversioned',url='https://uci.test/1',
                    file='abalone.data',upstream_sha256=hashlib.sha256(archive_bytes).hexdigest(),
                    source_role='official UCI distribution archive',archive_bytes=archive_bytes)
        with patch('extended.fresh_data._acquire',return_value=(frame,source)):
            prepare_task('abalone',self.cache,self.registry,download=True)
        artifact=self.cache/'sources'/'abalone.source'
        self.assertEqual(artifact.read_bytes(),archive_bytes)
        bundle=load_search_pool('abalone',self.cache,self.registry)
        self.assertGreater(len(bundle.y),0)
        artifact.write_bytes(artifact.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'archive changed'):
            load_search_pool('abalone',self.cache,self.registry)

    def test_duplicate_feature_groups_stay_within_one_reservation_partition(self):
        self.prepare('qsar_biodegradation')
        outer=self.cache/'sealed'/'qsar_biodegradation'
        inner=self.cache/'search'/'qsar_biodegradation'
        def arrays(directory):
            with np.load(directory/'development.npz',allow_pickle=False) as data:
                return data['x'].copy()
        outer_dev=arrays(outer)
        with np.load(outer/'final.npz',allow_pickle=False) as data:
            outer_final=data['x'].copy()
        self.assertFalse(set(map(tuple,outer_dev)) & set(map(tuple,outer_final)))
        inner_dev=arrays(inner)
        with np.load(inner/'final.npz',allow_pickle=False) as data:
            inner_final=data['x'].copy()
        self.assertFalse(set(map(tuple,inner_dev)) & set(map(tuple,inner_final)))

    def test_existing_family_exposure_and_missing_registry_block_preparation(self):
        source={'provider':'UCI','uci_id':1,'version':'unversioned'}
        family=digest({'provider':'UCI','identity':1,'version':'unversioned'})
        payload=json.loads(self.registry.read_text());payload[family]={'receipt':{}}
        self.registry.write_text(json.dumps(payload))
        with patch('extended.fresh_data._acquire',side_effect=AssertionError('check registry before acquisition')):
            with self.assertRaisesRegex(ValueError,'already opened'):
                prepare_task('abalone',self.cache,self.registry,download=True)


if __name__ == '__main__':
    unittest.main()
