from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tests.phase_a_c import test_extended_holdout as holdout_fixture
from extended.final import prepare_models,load_prepared_model
from extended.planning import assess_development
from extended.holdout import open_final
import numpy as np


class PreFinalModelTests(unittest.TestCase):
    def test_saved_development_assessment_can_be_audited_after_final_release_without_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture=holdout_fixture.HoldoutIsolationTests()
            bundle,_=fixture.prepare(root)
            destination,protocol,frozen=fixture.freeze(root,bundle,extra={'device':'cpu','datasets':{'fixture':{'task':'regression'}}})
            def partition(*args,**kwargs):
                return dict(development=np.arange(60),test=np.arange(60,80))
            first=assess_development(destination,protocol,{'fixture':bundle},partition,resume=False)
            open_final(bundle,destination,protocol,frozen)
            with patch('extended.planning.fit_model',side_effect=AssertionError('No post-release refit allowed')):
                second=assess_development(destination,protocol,{'fixture':bundle},partition,resume=True)
            self.assertEqual(first,second)
    def test_all_models_are_prepared_without_accessing_final_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            fixture=holdout_fixture.HoldoutIsolationTests()
            bundle,_=fixture.prepare(root)
            destination,protocol,frozen=fixture.freeze(root,bundle)
            with patch('extended.holdout.open_final',side_effect=AssertionError('premature final access')):
                manifest=prepare_models(destination,protocol,{'fixture':bundle},resume=False)
            self.assertGreater(len(manifest['models']),0)
            key=next(iter(manifest['models']))
            model=load_prepared_model(destination,protocol,frozen,key)
            self.assertEqual(len(model.predict(bundle.x[:2])),2)
            path=destination/'models'/key/'model.joblib'
            path.write_bytes(path.read_bytes()+b'corruption')
            with patch('extended.final.joblib.load') as load:
                with self.assertRaisesRegex(ValueError,'model artifact'):
                    load_prepared_model(destination,protocol,frozen,key)
            load.assert_not_called()


if __name__=='__main__':
    unittest.main()
