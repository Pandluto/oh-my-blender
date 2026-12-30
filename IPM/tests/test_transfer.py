"""Synthetic round trip on a planar panel, using two source views and an unseen third."""
import unittest
import numpy as np

from IPM.examples.transfer import estimate_panel


class Transfer(unittest.TestCase):
    def test_estimated_color_at_holdout_angle(self):
        baked, before, result = estimate_panel()
        np.testing.assert_array_equal(baked.sources, [1, 2, 1])
        self.assertEqual(result.valid, 3)
        self.assertLess(result.maximum, .01)
        self.assertLess(result.median, before.median)
