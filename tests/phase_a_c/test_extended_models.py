import unittest
import numpy as np
from extended.models import (fccd, sequential_core, quadratic, canonical, decode, surface_candidates,
                             space_filling, choose_observed, replication_schedule, initial_design,
                             initial_lhs, nested_space_filling_step, gp_proposal, random_pool_proposal,
                             _gp_candidate_pool)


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

    def test_initial_lhs_and_nested_continuation_preserve_rank_and_prefix(self):
        lhs = initial_lhs(28, seed=77)
        self.assertEqual(lhs.shape, (28, 4))
        self.assertEqual(len(np.unique(lhs, axis=0)), 28)
        self.assertEqual(np.linalg.matrix_rank(quadratic(lhs)), 15)
        np.testing.assert_array_equal(lhs, initial_lhs(28, seed=77))
        with self.assertRaises(ValueError):
            initial_lhs(14, seed=77)
        # Nested sequence up to 34 must share exact prefix with sequence up to 31, ignoring outcomes.
        hist_short = [dict(coded=p.tolist(), val_loss=1.0) for p in lhs]
        hist_long = [dict(coded=p.tolist(), val_loss=999.0) for p in lhs]
        for step in range(6):
            p_long = nested_space_filling_step(hist_long, seed=100 + step)
            hist_long.append(dict(coded=p_long.tolist(), val_loss=float(step)))
            if step < 3:
                p_short = nested_space_filling_step(hist_short, seed=100 + step)
                hist_short.append(dict(coded=p_short.tolist(), val_loss=0.0))
                np.testing.assert_array_equal(p_short, p_long)

    def test_random_pool_proposal_uses_same_candidate_pool_as_gp_and_ignores_outcomes(self):
        base = fccd()
        recs_a = [dict(coded=p.tolist(), val_loss=float(np.sum(p**2))) for p in base]
        recs_b = [dict(coded=p.tolist(), val_loss=float(-np.sum(p**2) + 10.0)) for p in base]
        unique = np.unique(base, axis=0)
        pool = _gp_candidate_pool(unique, seed=55, pool_size=256)
        rand_a = random_pool_proposal(recs_a, seed=55, pool_size=256)
        rand_b = random_pool_proposal(recs_b, seed=55, pool_size=256)
        gp_a = gp_proposal(recs_a, seed=55, pool_size=256)
        np.testing.assert_array_equal(rand_a, rand_b)
        self.assertTrue(any(np.array_equal(rand_a, cand) for cand in pool))
        self.assertTrue(any(np.array_equal(gp_a, cand) for cand in pool))

    def test_stabilized_gp_avoids_length_scale_collapse_on_noisy_clustered_quadratic(self):
        from extended.responses import response_model
        rng = np.random.default_rng(2026)
        pts = np.vstack([fccd(), rng.normal(0.0, 0.08, size=(36, 4)).clip(-1, 1)])
        pts = np.asarray([canonical(p) for p in pts])
        y = 1.5 + 1.2 * pts[:, 0] ** 2 + 0.8 * pts[:, 1] ** 2 + rng.normal(0.0, 0.08, size=len(pts))
        q = space_filling(32, seed=99)
        truth = 1.5 + 1.2 * q[:, 0] ** 2 + 0.8 * q[:, 1] ** 2
        stab = response_model(pts, y, 'gp', seed=7, gp_variant='stabilized')
        pred, _ = stab.predict(q, replicates=float('inf'))
        err = float(np.sqrt(np.mean((truth - pred) ** 2)))
        self.assertLess(err, 0.15)
        # Default legacy gp_proposal still agrees bit-for-bit with explicit gp_variant='legacy'
        recs = [dict(coded=p.tolist(), val_loss=float(v)) for p, v in zip(pts[:28], y[:28])]
        np.testing.assert_array_equal(
            gp_proposal(recs, seed=11, pool_size=128),
            gp_proposal(recs, seed=11, pool_size=128, gp_variant='legacy'),
        )


if __name__ == '__main__':
    unittest.main()
