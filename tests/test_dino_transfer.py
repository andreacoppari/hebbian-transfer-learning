import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments'))
import numpy as np
from dino_transfer import local_student

class LocalStudentTests(unittest.TestCase):
    def test_training_is_deterministic_and_learns_paired_signal(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(64, 64)).astype('float32')
        target = np.tile(x[:, :1], (1, 384))
        untrained = local_student(x, target, 4, epochs=0)(x)
        trained = local_student(x, target, 4, epochs=60)(x)
        repeated = local_student(x, target, 4, epochs=60)(x)
        np.testing.assert_array_equal(trained, repeated)
        self.assertLess(np.mean((trained-target)**2), np.mean((untrained-target)**2))

if __name__ == '__main__': unittest.main()
