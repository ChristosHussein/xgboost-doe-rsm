import json
from pathlib import Path
import tempfile
import unittest

from extended_common import RunEvidence, exclusive_run, seed_for


class ExtendedEvidenceTests(unittest.TestCase):
    def test_seed_streams_are_stable_and_method_independent(self):
        self.assertEqual(seed_for(42, 'housing', 2, 4, 1), seed_for(42, 'housing', 2, 4, 1))
        values = {seed_for(42, dataset, split, inner, stream)
                  for dataset in ['housing', 'concrete'] for split in range(6)
                  for inner in range(5) for stream in range(4)}
        self.assertEqual(len(values), 240)

    def test_resume_preserves_observations_and_rejects_contract_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            with exclusive_run(temporary):
                run = RunEvidence(temporary, {'budget': 140}, ['housing', 0, 0, 'tpe'])
                run.write('evaluation_000000', {'rmse': .3})
                resumed = RunEvidence(temporary, {'budget': 140}, ['housing', 0, 0, 'tpe'], resume=True)
                self.assertEqual(resumed.evaluations(), [{'rmse': .3}])
                with self.assertRaises(ValueError):
                    resumed.write('evaluation_000000', {'rmse': .2})
                with self.assertRaises(ValueError):
                    RunEvidence(temporary, {'budget': 141}, ['housing', 0, 0, 'tpe'], resume=True)
                with self.assertRaises(FileExistsError):
                    RunEvidence(temporary, {'budget': 140}, ['housing', 0, 0, 'tpe'])

    def test_corruption_and_missing_evaluations_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = RunEvidence(temporary, {}, ['toy'])
            run.write('evaluation_000001', {'rmse': .3})
            with self.assertRaises(ValueError):
                run.evaluations()
            path = Path(temporary)/'evaluation_000001.json'
            record = json.loads(path.read_text()); record['payload']['rmse'] = .2
            path.write_text(json.dumps(record))
            with self.assertRaises(ValueError):
                run.read('evaluation_000001')

    def test_record_names_cannot_escape_the_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = RunEvidence(temporary, {}, ['toy'])
            with self.assertRaises(ValueError):
                run.write('../outside', {})
            with self.assertRaises(ValueError):
                run.read('../outside')


if __name__ == '__main__':
    unittest.main()
