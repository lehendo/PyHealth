"""KMM problems too big for the local GPUs are staged for a larger one and picked up when solved."""

import os
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.shared.weight_cache import cache_path
from pyhealth.calib.predictionset import KMMCP
from pyhealth.calib.predictionset.covariate import kmm_cp_weights
from tests.core.test_cpbench_shift_methods import make


class TestStaging(unittest.TestCase):
    def test_a_big_problem_is_staged_then_read_back_once_solved(self):
        ev = make(KMMCP, {"permutations": 5, "weight_bound": 5.0}, options={"calibration_kwargs": {}})
        with tempfile.TemporaryDirectory() as stage, tempfile.TemporaryDirectory() as cache:
            env = {"CPBENCH_KMM_STAGE": stage, "CPBENCH_KMM_STAGE_MIN_N": "10"}
            with patch.dict(os.environ, env):
                first = CPBench().evaluate([ev], cache_dir=Path(cache))[ev]
            self.assertEqual(first.status, "failed")
            staged = sorted(Path(stage).glob("*.npz"))
            self.assertEqual(len(staged), 1)
            data = np.load(staged[0])
            weights, bandwidth = kmm_cp_weights(data["cal"], data["test"], 5.0, permutations=5, random_state=42)
            with open(Path(stage) / f"{staged[0].stem}.result.pkl", "wb") as file:
                pickle.dump(((weights, bandwidth), 1.0), file)
            with patch.dict(os.environ, env):
                second = CPBench().evaluate([ev], cache_dir=Path(cache))[ev]
            self.assertEqual(second.status, "success", second.metadata)
            direct = CPBench().evaluate([ev])[ev]
            for name in ("set_size", "miscoverage_overall_ps"):
                self.assertAlmostEqual(float(second.metrics[name]), float(direct.metrics[name]), msg=name)


if __name__ == "__main__":
    unittest.main()
