import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from extended.common import RunEvidence
from extended.final import freeze_selections, final_evaluation, verify_gate


class FinalGateTests(unittest.TestCase):
    def fixture(self, destination):
        contract = dict(datasets={'fixture': {}}, splits=2, seeds=2, methods=['Static_FCCD'],
                        baseline_methods=[], search_fit_budget=1, folds=1, sources={})
        for split in range(2):
            cap = {'trees': 2}
            directory = destination/'fixture'/f'split_{split:02d}'/'calibration'
            run = RunEvidence(directory, contract, ['fixture', split, 'calibration'])
            run.write('summary', cap)
            for inner in range(2):
                directory = destination/'fixture'/f'split_{split:02d}'/f'seed_{inner:02d}'/'Static_FCCD'
                run = RunEvidence(directory, dict(protocol=contract, calibration=cap),
                                  ['fixture', split, inner, 'Static_FCCD'])
                run.write('evaluation_000000', dict(actual_model_fits=1, coded=[0., 0., 0., 0.],
                    val_loss=.5, eval_index=1, cumulative_wall_clock_sec=2.))
                run.write('selection', dict(selection_frozen=True, trees=2, search_seconds=2.,
                    proposals={'accuracy': [0., 0., 0., 0.], 'compromise': [0., 0., 0., 0.]}))
        return contract

    def test_missing_search_prevents_any_final_fit(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            contract = self.fixture(destination)
            missing = destination/'fixture/split_01/seed_01/Static_FCCD/selection.json'
            missing.unlink()
            with patch('extended.final.fit_model') as fit:
                with self.assertRaises(KeyError):
                    final_evaluation(destination, contract, {}, None, resume=False)
                fit.assert_not_called()
            self.assertFalse((destination/'frozen_selections.json').exists())

    def test_postfreeze_development_mutation_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary)
            contract = self.fixture(destination)
            frozen = freeze_selections(destination, contract)
            verify_gate(destination, contract, frozen)
            path = destination/'fixture/split_00/seed_00/Static_FCCD/evaluation_000000.json'
            with path.open('ab') as stream:
                stream.write(b' ')
            with self.assertRaises(ValueError):
                verify_gate(destination, contract, frozen)


if __name__ == '__main__':
    unittest.main()
