import unittest
import numpy as np

from extended.models import fccd
from extended.responses import response_model,panel_coordinates


class ResponseAssessmentTests(unittest.TestCase):
    def test_quadratic_recovers_known_curvature_and_interaction(self):
        def oracle(x):
            return 2+x[:,0]+x[:,1]**2+3*x[:,0]*x[:,2]
        train=fccd()
        model=response_model(train,oracle(train),'quadratic',seed=42)
        query=np.random.default_rng(1).uniform(-1,1,(30,4))
        mean,sd=model.predict(query)
        np.testing.assert_allclose(mean,oracle(query),atol=1e-10)
        self.assertTrue(np.all(sd>=0))

    def test_global_panel_does_not_depend_on_selected_points(self):
        a=panel_coordinates([[0,0,0,0],[1,1,1,1]],seed=42,global_count=20,local_count=8)
        b=panel_coordinates([[-1,-1,-1,-1],[.5,.5,.5,.5]],seed=42,global_count=20,local_count=8)
        np.testing.assert_array_equal(a['global'],b['global'])
        self.assertFalse(np.array_equal(a['local'],b['local']))
        self.assertTrue(np.all(np.abs(a['local'])<=1))
        for points in a.values():
            self.assertTrue(np.allclose((6+3*points[:,1]),np.round(6+3*points[:,1])))

    def test_unidentified_quadratic_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'rank'):
            response_model(np.zeros((20,4)),np.ones(20),'quadratic',seed=42)


if __name__=='__main__':
    unittest.main()
