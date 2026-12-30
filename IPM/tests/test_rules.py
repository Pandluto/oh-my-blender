"""Run with python -m unittest IPM.tests.test_rules from the checkout."""
import unittest
import numpy as np
from IPM.algorithms.rules import fit_bays, collar_apothem


class TestRules(unittest.TestCase):
    def test_holdout_and_resize(self):
        rule = fit_bays(12, [0, 1, 3, 4], [2, 4, 8, 10], total=5)
        self.assertAlmostEqual(rule.rms, 0)
        self.assertAlmostEqual(rule.centers(12)[2], 6)
        np.testing.assert_allclose(rule.centers(15), [2.5, 4.5, 6.5, 8.5, 10.5, 12.5])

    def test_noisy_and_asymmetric(self):
        a = fit_bays(12, [0, 1, 4], [2, 4.1, 10], total=5)
        self.assertLess(a.rms, 0.1)
        b = fit_bays(12, [0, 1, 4], [3, 5, 11], total=5)
        self.assertGreater(b.rms, 0.8)
        with self.assertRaises(ValueError):
            a.centers(1)

    def test_invalid_repeats(self):
        for indices in ([0, 0], [-1, 1], [0, 5], [0, 1.2], [0, np.nan]):
            with self.assertRaises(ValueError):
                fit_bays(12, indices, [2, 4], total=5)

    def test_face_normals(self):
        p = [[1, 1], [-1, -1]]
        self.assertAlmostEqual(collar_apothem(p, 4, 0.1), 1.1)
        self.assertAlmostEqual(collar_apothem(p, 8, 0.1), np.sqrt(2) + 0.1)
        with self.assertRaises(ValueError):
            collar_apothem(p, 8, -1)


if __name__ == "__main__":
    unittest.main()
