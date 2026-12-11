import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / 'experiments'))
import numpy as np
from cifar_transfer import cka, cosine, subset

class MetricsTests(unittest.TestCase):
    def test_self_similarity_and_cka_translation_invariance(self):
        x=np.random.default_rng(42).normal(size=(30,7))
        self.assertAlmostEqual(cka(x,x),1.0)
        self.assertAlmostEqual(cka(x,x+3),1.0)
        self.assertAlmostEqual(cosine(x,x),1.0,places=7)

    def test_stratified_subset_is_reproducible(self):
        y=np.repeat(np.arange(10),100)
        a=subset(y,200,42)
        np.testing.assert_array_equal(a,subset(y,200,42))
        np.testing.assert_array_equal(np.bincount(y[a]),np.full(10,20))

if __name__=='__main__': unittest.main()
