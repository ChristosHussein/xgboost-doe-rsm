"""Unit tests for deterministic post-hoc diagnostics helpers."""
import unittest

import numpy as np

from extended.extension_posthoc_diagnostics import _cover_grid, _decode_depth, _paired_t_summary


class TestPosthocDiagnostics(unittest.TestCase):
    def test_paired_t_summary_exact(self):
        vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        out = _paired_t_summary(vals)
        self.assertEqual(out['n'], 5)
        self.assertAlmostEqual(out['mean'], 3.0)
        self.assertAlmostEqual(out['sd'], float(np.std(vals, ddof=1)))
        self.assertLess(out['ci95'][0], 3.0)
        self.assertLess(3.0, out['ci95'][1])
        self.assertGreater(out['p_value'], 0.0)
        self.assertLess(out['p_value'], 0.05)

    def test_decode_depth_and_cover_grid(self):
        self.assertEqual(_decode_depth([0.0, -1.0, 0.0, 0.0]), 3)
        self.assertEqual(_decode_depth([0.0, 0.0, 0.0, 0.0]), 6)
        self.assertEqual(_decode_depth([0.0, 1.0, 0.0, 0.0]), 9)
        g1 = _cover_grid(seed=42, count=64)
        g2 = _cover_grid(seed=42, count=64)
        self.assertEqual(g1.shape, (64, 4))
        self.assertTrue(np.array_equal(g1, g2))
        self.assertTrue(np.all((g1 >= -1.0) & (g1 <= 1.0)))
        depths = np.round(6.0 + 3.0 * g1[:, 1])
        self.assertTrue(set(depths.tolist()).issubset({3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0}))


if __name__ == '__main__':
    unittest.main()
