import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd

from extended_tasks import load_task
from extended_models import development_evaluation


class TaskAdapterTests(unittest.TestCase):
    def test_classification_fixture_is_explicit_and_probabilities_are_scored(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                load_task('classification_smoke',folder)
            x,y,metadata=load_task('classification_smoke',folder,fixtures=True)
        result=development_evaluation(x,y,[0,0,0,0],folds=2,split_seed=1,model_seed=2,
            trees=2,device='cpu',warmup=1,calls=2,task=metadata)
        self.assertEqual(result['response'],'one_minus_macro_f1')
        self.assertTrue(0<=result['val_loss']<=1)
        self.assertTrue(all('macro_f1' in f and 'log_loss' in f for f in result['folds']))

    def test_bank_drops_duration_and_keeps_category_transform_fold_local(self):
        frame=pd.DataFrame({'age':[30,40,50,60], 'job':['a','a','b','c'],
                            'duration':[10,20,30,40], 'y':['no','yes','no','yes']})
        with tempfile.TemporaryDirectory() as folder:
            with patch('extended_tasks._acquire',return_value=(frame,{'provider':'UNIT_FIXTURE'})):
                with patch('extended_tasks.NEW_TASKS',{'bank_marketing':dict(task='classification',shape=[4,3],target='y')}):
                    x,y,metadata=load_task('bank_marketing',folder,download=True)
            self.assertNotIn('duration',metadata['features'])
            self.assertEqual(x.shape,(4,2))
            np.testing.assert_array_equal(y,[0,1,0,1])
            x2,y2,again=load_task('bank_marketing',folder)
            np.testing.assert_array_equal(x,x2)
            self.assertEqual(metadata,again)

    def test_raw_acquisition_is_blocked_once_sealed(self):
        with tempfile.TemporaryDirectory() as folder:
            directory=Path(folder)/'sealed'/'spambase'
            directory.mkdir(parents=True)
            (directory/'manifest.json').write_text('{}')
            with patch('extended_tasks._acquire') as acquire:
                with self.assertRaisesRegex(ValueError,'development-only'):
                    load_task('spambase',folder,download=True)
            acquire.assert_not_called()


if __name__=='__main__':
    unittest.main()
