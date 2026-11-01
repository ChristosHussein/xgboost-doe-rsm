import unittest
import numpy as np
from extended_explanations import oracle,oracle_shap,oracle_indices,coalition_attributions,sensitivity_indices


class KnownStructureTests(unittest.TestCase):
    def test_exact_coalitions_match_closed_form_oracle_including_interactions(self):
        rng=np.random.default_rng(42)
        background=rng.uniform(-1,1,(12,4));query=rng.uniform(-1,1,(8,4))
        for name in ['additive','interaction','nonlinear','threshold','heteroscedastic']:
            result=coalition_attributions(lambda x:oracle(name,x),background,query)
            phi,pairs=oracle_shap(name,background,query)
            np.testing.assert_allclose(result.raw_shap_values,phi,atol=1e-10)
            np.testing.assert_allclose(result.raw_interaction_values,pairs,atol=1e-10)

    def test_functional_total_effects_include_interactions_and_curvature(self):
        truth=oracle_indices('interaction')
        estimate=sensitivity_indices(lambda x:oracle('interaction',x),seed=42,n=4096)
        np.testing.assert_allclose(estimate['total_order'],truth['total_order'],atol=.02)
        np.testing.assert_allclose(estimate['first_order'],truth['first_order'],atol=.02)
        self.assertGreater(truth['total_order'][0],truth['first_order'][0])
        self.assertGreater(truth['first_order'][1],0)


if __name__=='__main__':
    unittest.main()
