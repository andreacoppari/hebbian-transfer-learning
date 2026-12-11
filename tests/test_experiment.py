import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import numpy as np
import torch
from run import hebb, encoder, features

class ExperimentTests(unittest.TestCase):
    def test_hebb_matches_nearest_class_centroid(self):
        x = np.array([[0., 0.], [2., 0.], [0., 2.], [2., 2.], [4., 4.], [6., 4.]])
        y = np.array([0, 0, 1, 2, 3, 4])
        q = np.array([[1., .1], [4., 3.9], [0., 1.9]])
        centers = np.array([x[y == c].mean(0) for c in range(5)])
        expected = ((q[:, None, :] - centers[None, :, :]) ** 2).sum(2).argmin(1)
        np.testing.assert_array_equal(hebb(x, y, q), expected)

    def test_encoder_is_reproducible_and_feature_extraction_does_not_change_weights(self):
        x = np.zeros((10, 64), dtype=np.float32)
        a = encoder(3, x, np.arange(10) % 5, False)
        b = encoder(3, x, np.arange(10) % 5, False)
        before = [p.detach().clone() for p in a.parameters()]
        np.testing.assert_array_equal(features(a, x), features(b, x))
        for p, original in zip(a.parameters(), before):
            self.assertTrue(torch.equal(p, original))

if __name__ == '__main__': unittest.main()
