import unittest
import numpy as np
from extended_models import (fccd, sequential_core, quadratic, canonical, decode, surface_candidates,
                             space_filling, choose_observed,replication_schedule,initial_design)


class ExtendedModelTests(unittest.TestCase):
    def test_design_rank_and_integer_projection(self):
        self.assertEqual(fccd().shape, (28, 4))
        self.assertEqual(sequential_core().shape, (28, 4))
        self.assertEqual(np.linalg.matrix_rank(quadratic(fccd())), 15)
        np.testing.assert_array_equal(sequential_core(),fccd())
        self.assertEqual(np.linalg.matrix_rank(quadratic(sequential_core())), 15)
        self.assertEqual(initial_design(20).shape,(20,4))
        self.assertEqual(np.linalg.matrix_rank(quadratic(initial_design(20))),15)
        point = canonical([.5, .41, -.4, .6])
        self.assertEqual(decode(point)['max_depth'], 7)

    def test_preplanned_augmentation_is_independent_reproducible_and_full_rank(self):
        a=space_filling(28,seed=42,exclude=fccd())
        np.testing.assert_array_equal(a,space_filling(28,seed=42,exclude=fccd()))
        self.assertEqual(len(np.unique(a,axis=0)),28)
        self.assertTrue(np.all(np.abs(a)<=1))
        self.assertTrue(np.all(np.linalg.norm(a[:,None]-fccd(),axis=2)>1e-6))
        self.assertEqual(np.linalg.matrix_rank(quadratic(a)),15)
        self.assertFalse(np.array_equal(a,space_filling(28,seed=43,exclude=fccd())))

    def test_constrained_compromise_cannot_select_infeasible_observation(self):
        cap=dict(latency_cap_us=10.,reference_loss=100.,reference_latency=100.)
        rows=[dict(coded=[0.,0.,0.,0.],val_loss=90.,latency_us=9.),
              dict(coded=[1.,0.,0.,0.],val_loss=1.,latency_us=11.)]
        choices=choose_observed(rows,'Constrained_TPE',cap)
        self.assertEqual(choices['accuracy'],rows[0]['coded'])
        self.assertEqual(choices['compromise'],rows[0]['coded'])
        self.assertEqual(choose_observed(rows[1:],'Constrained_TPE',cap),dict(accuracy=None,compromise=None))

    def test_offcentre_replication_uses_budgeted_common_slots(self):
        slots=replication_schedule(56,8,seed=42)
        self.assertEqual(len(slots),8)
        self.assertTrue(all(28<=i<56 for i in slots))
        self.assertTrue(all(np.any(np.asarray(p)!=0) for p in slots.values()))
        self.assertEqual(slots,replication_schedule(56,8,seed=42))
        self.assertEqual(len(np.unique(np.asarray(list(slots.values())),axis=0)),8)

    def test_surrogate_selection_targets_integer_feasible_interior_optimum(self):
        rows = [dict(coded=x.tolist(), val_loss=float(np.sum((x-[.2, 1/3, -.3, .1])**2)+1),
                     latency_us=float(100+10*x[1])) for x in fccd()]
        result = surface_candidates(rows, seed=1, reference_loss=10, reference_latency=300)
        np.testing.assert_allclose(result['accuracy'], [.2, 1/3, -.3, .1], atol=1e-4)


if __name__ == '__main__':
    unittest.main()
