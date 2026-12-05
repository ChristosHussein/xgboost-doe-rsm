import unittest
import numpy as np
from extended.analysis import reconstruct_metrics,verified_metrics,rectangle_hypervolume


class OutcomeReconstructionTests(unittest.TestCase):
    def test_hypervolume_counts_overlapping_rectangles_once(self):
        rows=[dict(val_loss=1.,latency_us=3.),dict(val_loss=2.,latency_us=2.),
              dict(val_loss=3.,latency_us=3.),dict(val_loss=9.,latency_us=1.)]
        self.assertEqual(rectangle_hypervolume(rows,(4.,4.)),5.)
    def test_aliases_preserve_authoritative_values_after_independent_reconstruction(self):
        y=np.arange(32,dtype=float)
        p=np.random.default_rng(1).normal(size=32)
        rmse=float(np.sqrt(np.mean((y-p)**2)))
        scale=float(np.std(y,ddof=1))
        outcome=dict(task='regression',test_labels=y.tolist(),test_predictions=p.tolist(),
            test_loss=rmse,normalized_loss=rmse/scale,target_sd=scale,rmse=rmse)
        cached=verified_metrics(outcome,outcome)
        self.assertEqual(cached['test_loss'],outcome['test_loss'])
        self.assertEqual(cached['normalized_loss'],outcome['normalized_loss'])
        altered=dict(outcome,test_loss=rmse+.01)
        with self.assertRaises(ValueError):
            verified_metrics(outcome,altered)

    def test_classification_metrics_from_saved_predictions(self):
        outcome=dict(task='classification',test_labels=[0,0,1,1],test_predictions=[0,1,1,1],
            test_probabilities=[[.8,.2],[.4,.6],[.3,.7],[.1,.9]])
        result=reconstruct_metrics(outcome)
        expected=(2/3+4/5)/2
        self.assertAlmostEqual(result['macro_f1'],expected)
        self.assertAlmostEqual(result['test_loss'],1-expected)
        self.assertAlmostEqual(result['log_loss'],-np.mean(np.log([.8,.4,.7,.9])))
        self.assertEqual(result['normalized_loss'],result['test_loss'])

    def test_regression_metrics_and_corrupt_classification_probabilities(self):
        result=reconstruct_metrics(dict(task='regression',test_labels=[1,2,3],test_predictions=[1,3,4]))
        self.assertAlmostEqual(result['test_loss'],np.sqrt(2/3))
        self.assertAlmostEqual(result['normalized_loss'],np.sqrt(2/3))
        with self.assertRaises(ValueError):
            reconstruct_metrics(dict(task='classification',test_labels=[0,1],test_predictions=[0,1],
                test_probabilities=[[.8,.5],[.2,.8]]))


if __name__=='__main__':
    unittest.main()
