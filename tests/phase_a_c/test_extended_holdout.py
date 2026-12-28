import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from extended.common import RunEvidence, atomic_json, digest
from extended.final import freeze_selections
from extended.holdout import prepare_holdout, load_development, open_final,bind_access_policy,assert_development_unopened


class HoldoutIsolationTests(unittest.TestCase):
    def test_full_release_without_readiness_and_real_data_in_smoke_are_blocked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);bundle,_=self.prepare(root)
            destination,protocol,frozen=self.freeze(root,bundle,extra={'mode':'full'})
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaises(FileNotFoundError):
                    open_final(bundle,destination,protocol,frozen)
            load.assert_not_called()
            x=np.arange(400.).reshape(100,4);y=np.arange(100.)
            prepare_holdout(x,y,dict(dataset='real_fixture',scientific=True,sha256='declared-source'),
                root/'real_fixture',seed=1)
            real=load_development(root/'real_fixture')
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaisesRegex(ValueError,'cannot release real'):
                    open_final(real,root/'missing',dict(mode='smoke'),{})
            load.assert_not_called()

    def test_chronological_and_group_holdouts_do_not_overlap(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);x=np.arange(400.).reshape(100,4);y=np.arange(100.)
            metadata=dict(dataset='fixture',scientific=False,array_sha256='fixture-source')
            prepare_holdout(x,y,metadata,root/'chronological',seed=1,chronological=True)
            chron=load_development(root/'chronological')
            self.assertEqual(chron.row_ids.tolist(),list(range(80)))
            groups=np.repeat(np.arange(10),10)
            prepare_holdout(x,y,metadata,root/'grouped',seed=1,groups=groups)
            grouped=load_development(root/'grouped')
            remaining=np.setdiff1d(np.arange(100),grouped.row_ids)
            self.assertFalse(set(groups[grouped.row_ids])&set(groups[remaining]))

    def prepare(self, root, *, name='fixture'):
        x = np.arange(400., dtype=float).reshape(100, 4)
        y = np.arange(100., dtype=float)
        manifest = prepare_holdout(x, y, dict(dataset=name, scientific=False,
            array_sha256=hashlib.sha256(np.column_stack([x, y]).tobytes()).hexdigest()),
            root/'data'/name, seed=33)
        return load_development(root/'data'/name), manifest

    def freeze(self, root, bundle, *, seed=1,extra=None):
        destination = root/f'campaign_{seed}'
        protocol = dict(mode='smoke', master_seed=seed, sources={}, datasets={'fixture':{}},
            holdout_manifests={'fixture':bundle.manifest_sha256}, splits=1, seeds=1,
            methods=['Static_FCCD'], baseline_methods=[], folds=1, search_fit_budget=1)
        protocol.update(extra or {})
        cap = {'trees':2}
        run = RunEvidence(destination/'fixture/split_00/calibration', protocol, ['fixture',0,'calibration'])
        run.write('summary',cap)
        run = RunEvidence(destination/'fixture/split_00/seed_00/Static_FCCD',
            dict(protocol=protocol,calibration=cap), ['fixture',0,0,'Static_FCCD'])
        run.write('evaluation_000000',dict(actual_model_fits=1,coded=[0.,0.,0.,0.],
            val_loss=1.,eval_index=1,cumulative_wall_clock_sec=1.))
        run.write('selection',dict(selection_frozen=True,trees=2,search_seconds=1.,
            proposals={'accuracy':[0.,0.,0.,0.]}))
        atomic_json(destination/'measurement_contract.json',{'protocol':protocol})
        frozen = freeze_selections(destination,protocol)
        return destination,protocol,frozen

    def test_development_loader_never_opens_final_payload(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            bundle,manifest=self.prepare(root)
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                again=load_development(bundle.directory)
            self.assertEqual(len(again.y),80)
            self.assertEqual(len(load.call_args_list),1)
            self.assertEqual(Path(load.call_args.args[0]).name,'development.npz')
            self.assertFalse(hasattr(again,'test_y'))
            self.assertFalse(again.y.flags.writeable)
            self.assertEqual(len(set(again.row_ids)),80)

    def test_no_final_access_without_real_complete_freeze(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); bundle,_=self.prepare(root)
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaises((ValueError,FileNotFoundError)):
                    open_final(bundle,root/'empty',{}, {})
            load.assert_not_called()
            self.assertFalse((bundle.directory.parent/'final_access_registry.json').exists())

    def test_final_release_is_bound_once_to_the_frozen_campaign(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); bundle,_=self.prepare(root)
            destination,protocol,frozen=self.freeze(root,bundle)
            x,y,ids=open_final(bundle,destination,protocol,frozen)
            self.assertEqual(len(y),20)
            self.assertFalse(set(ids)&set(bundle.row_ids))
            np.testing.assert_array_equal(y,ids.astype(float))
            again=open_final(bundle,destination,protocol,frozen)
            np.testing.assert_array_equal(y,again[1])
            other,p2,f2=self.freeze(root,bundle,seed=2)
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaisesRegex(ValueError,'already opened'):
                    open_final(bundle,other,p2,f2)
            load.assert_not_called()

    def test_early_guard_uses_the_same_source_registry_across_cache_directories(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);bundle,_=self.prepare(root)
            bind_access_policy(bundle,root/'persistent_registry.json')
            assert_development_unopened(bundle)
            destination,protocol,frozen=self.freeze(root,bundle)
            open_final(bundle,destination,protocol,frozen)
            with self.assertRaisesRegex(ValueError,'already opened'):
                assert_development_unopened(bundle)
            other,_=self.prepare(root/'another_cache')
            bind_access_policy(other,root/'persistent_registry.json')
            with self.assertRaisesRegex(ValueError,'already opened'):
                assert_development_unopened(other)
            (root/'persistent_registry.json').unlink()
            with self.assertRaisesRegex(ValueError,'registry is missing'):
                assert_development_unopened(bundle)
            with self.assertRaises(ValueError):
                bind_access_policy(bundle,root/'persistent_registry.json')

    def test_changed_evidence_or_dataset_fails_before_loading_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); bundle,_=self.prepare(root)
            destination,protocol,frozen=self.freeze(root,bundle)
            path=destination/'fixture/split_00/seed_00/Static_FCCD/evaluation_000000.json'
            path.write_bytes(path.read_bytes()+b' ')
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaisesRegex(ValueError,'changed'):
                    open_final(bundle,destination,protocol,frozen)
            load.assert_not_called()

    def test_real_pilot_cannot_release_test_even_after_freeze(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);bundle,_=self.prepare(root)
            destination,protocol,frozen=self.freeze(root,bundle)
            protocol['mode']='pilot'
            with patch('extended.holdout.np.load',wraps=np.load) as load:
                with self.assertRaisesRegex(ValueError,'pilot'):
                    open_final(bundle,destination,protocol,frozen)
            load.assert_not_called()


if __name__=='__main__':
    unittest.main()
