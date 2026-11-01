import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import pandas as pd
from src.datasets_registry import load_dataset, _arff_frame


class DatasetRegistryTests(unittest.TestCase):
    def test_original_arff_quoted_target_identifier(self):
        frame = _arff_frame(b"@relation fixture\n@attribute theta numeric\n@attribute 'y' numeric\n@data\n1,2\n3,4\n")
        self.assertEqual(frame.columns.tolist(), ['theta', 'y'])
        self.assertEqual(frame.y.tolist(), [2., 4.])

    def test_offline_fixture_is_explicit_and_not_a_real_dataset_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                load_dataset('kin8nm', folder)
            with self.assertRaises(ValueError):
                load_dataset('friedman_smoke', folder)
            x, y, metadata = load_dataset('friedman_smoke', folder, fixtures=True)
            self.assertEqual(x.shape, (160, 8))
            self.assertFalse(metadata['scientific'])

    def test_cache_round_trip_and_tampering(self):
        frame = pd.DataFrame(np.arange(8192*9).reshape(8192, 9), columns=[*map(str, range(8)), 'y'])
        with tempfile.TemporaryDirectory() as folder:
            with patch('src.datasets_registry._official', return_value=(frame, 'y', {'provider': 'UNIT_FIXTURE'})):
                x, y, metadata = load_dataset('kin8nm', folder, download=True)
            np.testing.assert_array_equal(x, frame.drop(columns='y'))
            np.testing.assert_array_equal(y, frame.y)
            with (Path(folder)/'kin8nm.csv').open('ab') as stream:
                stream.write(b' ')
            with self.assertRaises(ValueError):
                load_dataset('kin8nm', folder)

    def test_wrong_shape_fails_before_cache_publication(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('src.datasets_registry._official', return_value=(pd.DataFrame({'y': [1, 2]}), 'y', {})):
                with self.assertRaises(ValueError):
                    load_dataset('kin8nm', folder, download=True)
            self.assertFalse((Path(folder)/'kin8nm.csv').exists())


if __name__ == '__main__':
    unittest.main()
