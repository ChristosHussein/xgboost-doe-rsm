import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.datasets import make_regression

import extended.extension_search as search
from extended.models import development_evaluation, fccd


class Bundle:
    def __init__(self, x, y, metadata=None):
        self.x, self.y = x, y
        self.row_ids = np.arange(len(y))
        self.directory = Path('.')
        self.manifest_sha256 = 'manifest-test'
        task = dict(dataset='synthetic_pilot_fixture', scientific=False,
                    task='regression', categorical_features=[],
                    prior_use='SYNTHETIC_FIXTURE')
        if metadata: task.update(metadata)
        self.metadata = {'identity': {'metadata': task}}


def protocol():
    return dict(version='research-extension-pilot-v1', mode='smoke', master_seed=44,
        folds=2, partition_ids=[0], optimizer_ids=[0,1], model_schedule_ids=[0],
        methods=['Planned_CCD','Sequential_CCD_GP'], initialization='ccd',
        initial_evaluations=28, checkpoints=[28,30], capacity_grid=[3],
        device='cpu', fit_threads=1, trees=2, timing={'enabled':False})


def fake_evaluation(x,y,point,seeds,protocol,task):
    score=float(np.sum(np.asarray(point)**2))
    return dict(coded=np.asarray(point).tolist(),natural={},folds=[
        dict(fold_id=i,model_seed=seed,val_loss=score,rmse=score,latency={'median_us':1})
        for i,seed in enumerate(seeds)],response='rmse',val_loss=score,
        latency_us=1.,actual_model_fits=len(seeds),elapsed_seconds=.001)


class ExtendedExtensionSearchTests(unittest.TestCase):
    def test_real_development_fits_use_explicit_crossed_fold_seeds(self):
        x,y=make_regression(n_samples=48,n_features=4,random_state=9)
        seeds=[1001,1002]
        result=development_evaluation(x,y,[0,0,0,0],folds=2,split_seed=17,
            model_seed=3,trees=2,device='cpu',warmup=0,calls=1,
            task={'task':'regression','categorical_features':[]},fold_seeds=seeds)
        self.assertEqual([r['model_seed'] for r in result['folds']],seeds)
        self.assertEqual(result['actual_model_fits'],2)
        with self.assertRaises(ValueError):
            development_evaluation(x,y,[0,0,0,0],folds=2,split_seed=17,
                model_seed=3,trees=2,device='cpu',warmup=0,calls=1,fold_seeds=[1])

    def test_crossed_shared_initialization_nested_checkpoints_and_resume(self):
        x,y=make_regression(n_samples=100,n_features=5,random_state=12)
        bundle=Bundle(x,y)
        with tempfile.TemporaryDirectory() as tmp:
            original=search._evaluate
            calls={'n':0}
            def interrupted(*args):
                calls['n']+=1
                if calls['n']==5: raise RuntimeError('synthetic interruption')
                return fake_evaluation(*args)
            class Model:
                def predict(self, values): return np.zeros(len(values))
                def __getitem__(self, index): return self
                def get_booster(self):
                    class Booster:
                        def save_config(self): return '{"learner":{"generic_param":{"device":"cpu"}}}'
                    return Booster()
            with patch.object(search,'_evaluate',interrupted), patch.object(search,'fit_model',return_value=Model()):
                with self.assertRaisesRegex(RuntimeError,'synthetic interruption'):
                    search.run_pilot_dataset(bundle,protocol(),tmp)
            with patch.object(search,'_evaluate',fake_evaluation), patch.object(search,'fit_model',return_value=Model()):
                summary=search.run_pilot_dataset(bundle,protocol(),tmp,resume=True)
            self.assertEqual(summary['status'],'PILOT_RUNNABLE')
            self.assertEqual(len(summary['cases']),4)
            for case in summary['cases']:
                self.assertEqual([len(case['evaluations']),len(case['checkpoint_selections'])],[30,2])
                self.assertEqual([r['evaluations'] for r in case['checkpoint_selections']],[28,30])
                self.assertEqual(case['evaluations'][0]['coded'],fccd()[0].tolist())
                self.assertEqual(case['evaluations'][0]['logical_model_fits'],2)
            self.assertTrue(any(r['copied_cache'] for c in summary['cases']
                                for r in c['evaluations'][:28]))
            for partition_rows in summary['assessment'].values():
                records=partition_rows['records']
                self.assertEqual({r['checkpoint_evaluations'] for r in records},{28,30})
                self.assertEqual({r['method_id'] for r in records},
                                 {'Planned_CCD','Sequential_CCD_GP'})
                self.assertTrue(all(r['label']=='PILOT_DEVELOPMENT_ONLY' for r in records))
                self.assertTrue(all('assessment_loss' in r for r in records))
            self.assertEqual(summary['runtime_totals']['status'],'PILOT_RUNNABLE')
            self.assertEqual(summary['partition_capacities'],{'0':3})
            self.assertEqual(summary['shared_initial_physical']['evaluation_count'],28)
            self.assertEqual(sum(r['physical_model_fits'] for c in summary['cases']
                                 for r in c['evaluations'][:28]),56)
            changed=Bundle(x,y+1)
            with patch.object(search,'_evaluate',fake_evaluation), patch.object(search,'fit_model',return_value=Model()):
                with self.assertRaisesRegex(ValueError,'source, or search-pool data changed'):
                    search.run_pilot_dataset(changed,protocol(),tmp,resume=True)

    def test_resume_counts_shared_fit_committed_before_case_record(self):
        x,y=make_regression(n_samples=90,n_features=4,random_state=13)
        bundle=Bundle(x,y)
        with tempfile.TemporaryDirectory() as tmp:
            original=search.RunEvidence.write
            interrupted={'value':False}
            def stop_after_shared(self,name,payload):
                if name=='evaluation_000000' and not interrupted['value']:
                    interrupted['value']=True
                    raise RuntimeError('stop between shared and case checkpoint')
                return original(self,name,payload)
            class Model:
                def predict(self, values): return np.zeros(len(values))
                def __getitem__(self, index): return self
                def get_booster(self):
                    class Booster:
                        def save_config(self): return '{"learner":{"generic_param":{"device":"cpu"}}}'
                    return Booster()
            with patch.object(search,'_evaluate',fake_evaluation), patch.object(search,'fit_model',return_value=Model()), \
                    patch.object(search.RunEvidence,'write',stop_after_shared):
                with self.assertRaisesRegex(RuntimeError,'between shared and case'):
                    search.run_pilot_dataset(bundle,protocol(),tmp)
            with patch.object(search,'_evaluate',fake_evaluation), patch.object(search,'fit_model',return_value=Model()):
                summary=search.run_pilot_dataset(bundle,protocol(),tmp,resume=True)
            self.assertEqual(summary['shared_initial_physical']['evaluation_count'],28)
            self.assertEqual(summary['shared_initial_physical']['model_fits'],56)
            self.assertEqual(sum(r['physical_model_fits'] for case in summary['cases']
                                 for r in case['evaluations'][:28]),56)

    def test_temporal_partitions_use_declared_expanding_windows(self):
        x=np.arange(100).reshape(50,2); y=np.arange(50)
        metadata={'split_policy':'chronological_final'}
        protocol_value=dict(partition_ids=[0,1],temporal_train_fractions={'0':.6,'1':.8})
        train0,assessment0=search._partition(x,y,metadata,0,0,protocol_value)
        train1,assessment1=search._partition(x,y,metadata,1,1,protocol_value)
        self.assertEqual((len(train0),len(assessment0)),(30,10))
        self.assertEqual((len(train1),len(assessment1)),(40,10))
        self.assertTrue(np.array_equal(assessment0,np.arange(30,40)))
        self.assertTrue(np.array_equal(assessment1,np.arange(40,50)))

    def test_exact_duplicate_features_stay_together_in_pilot_partition(self):
        x=np.repeat(np.arange(30).reshape(-1,1),2,axis=0)
        y=np.tile([0,1],30)
        train,assessment=search._partition(x,y,{},17,0,{'partition_ids':[0]})
        self.assertTrue(set(np.unique(x[train]).tolist()).isdisjoint(
                        np.unique(x[assessment]).tolist()))


if __name__ == '__main__':
    unittest.main()
