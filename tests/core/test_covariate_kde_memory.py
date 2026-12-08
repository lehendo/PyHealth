"""The densities of fit_kde are the same however the kernel table is split up."""

import unittest
from unittest.mock import patch

import numpy as np

from pyhealth.calib.calibration.kcal.kde import RBFKernelMean
from pyhealth.calib.predictionset.covariate import covariate_label, fit_kde


class TestKernelBlocks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.cal = rng.normal(size=(120, 6)).astype(np.float32)
        self.test = rng.normal(0.5, size=(90, 6)).astype(np.float32)
        self.query = rng.normal(size=(71, 6)).astype(np.float32)

    def densities(self, entries):
        sizes = []
        original = RBFKernelMean.forward

        def record(kernel, x, x1=None):
            sizes.append(len(x) * len(x1))
            return original(kernel, x, x1)

        with patch.object(covariate_label, "_KERNEL_ENTRIES", entries), \
                patch.object(RBFKernelMean, "forward", record):
            kde_cal, kde_test = fit_kde(self.cal, self.test, bandwidth=0.7)
            out = kde_cal(self.query), kde_test(self.query)
        return out, sizes

    def test_blocks_give_the_densities_of_the_full_table(self):
        diff = self.query[:, None, :] - self.cal[None, :, :]
        expected = np.exp(-(diff**2).sum(-1) / (6 * 0.7)).mean(axis=1)
        (whole_cal, whole_test), sizes = self.densities(2**25)
        self.assertEqual(sizes, [71 * 120, 71 * 90])
        np.testing.assert_allclose(whole_cal, expected, rtol=1e-5)
        (cal, test), sizes = self.densities(3600)  # 30 and 40 query points at a time
        np.testing.assert_allclose(cal, whole_cal, rtol=1e-5)
        np.testing.assert_allclose(test, whole_test, rtol=1e-5)
        self.assertLessEqual(max(sizes), 3600)
        self.assertEqual(len(sizes), 3 + 2)

    def test_a_table_smaller_than_one_row_still_runs(self):
        (cal, _), sizes = self.densities(10)
        self.assertEqual(len(cal), 71)
        self.assertEqual(sizes[:71], [120] * 71)

    def test_one_point_and_no_points(self):
        kde_cal, _ = fit_kde(self.cal, self.test)
        self.assertEqual(kde_cal(self.query[0]).shape, (1,))
        self.assertEqual(kde_cal(self.query[:0]).shape, (0,))


if __name__ == "__main__":
    unittest.main()
