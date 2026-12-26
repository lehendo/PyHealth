"""Patient folds, model cache keys and row matching behind the CPBench CV+ and jackknife adapters."""

import unittest

import numpy as np

from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    _model_cache_key,
    cv_fold_of_row,
)
from pyhealth.benchmarks.cpbench.shared.subgroups import _match_rows


class TestFolds(unittest.TestCase):
    class Rows:
        patient_to_index = {}
        _next = 0
        for _i in range(40):
            patient_to_index[f"p{_i}"] = list(range(_next, _next + 1 + _i % 3)); _next += 1 + _i % 3

        def __len__(self):
            return 1 + max(r for rows in self.patient_to_index.values() for r in rows)

    def test_folds_hold_whole_patients_and_balance_their_count(self):
        rows = self.Rows(); folds = cv_fold_of_row(rows, 10, seed=5)
        self.assertEqual(len(folds), len(rows))
        for patient, index in rows.patient_to_index.items():
            self.assertEqual(len(set(folds[index].tolist())), 1)
        counts = np.bincount([folds[index[0]] for index in rows.patient_to_index.values()], minlength=10)
        self.assertEqual(counts.max() - counts.min(), 0)                                 # 40 patients over 10 folds
        np.testing.assert_array_equal(folds, cv_fold_of_row(rows, 10, seed=5))
        self.assertFalse(np.array_equal(folds, cv_fold_of_row(rows, 10, seed=6)))

    def test_bad_k(self):
        for k in (1, 2.5, 41):
            with self.assertRaises(ValueError):
                cv_fold_of_row(self.Rows(), k, seed=0)

    def test_the_cache_key_separates_folds_from_bootstrap_members_and_keeps_old_keys(self):
        base = {"dataset": 1, "task": 2, "model": 3, "protocol": {"split": 4, "seed": 5, "batch_size": 6, "device": "cpu"}}
        with_fold = lambda i: {**base, "protocol": {**base["protocol"], "cv": {"index": i, "k": 10}}}
        with_boot = {**base, "protocol": {**base["protocol"], "bootstrap": {"index": 0, "n_models": 10, "block_size": 1}}}
        keys = {_model_cache_key(base), _model_cache_key(with_fold(0)), _model_cache_key(with_fold(1)), _model_cache_key(with_boot)}
        self.assertEqual(len(keys), 4)


class TestRowMatching(unittest.TestCase):
    def test_match_rows_patient_by_patient(self):
        mine = ["b", "a", "c", "a", "b"]
        reference = ["a", "a", "b", "b", "c"]
        permutation = _match_rows(mine, reference)
        self.assertEqual([mine[i] for i in permutation], reference)
        self.assertEqual(permutation.tolist(), [1, 3, 0, 4, 2])                         # a patient's k-th row goes to its k-th place
        self.assertIsNone(_match_rows(["a"], ["b"]))
        self.assertIsNone(_match_rows(["a", "a"], ["a"]))


if __name__ == "__main__":
    unittest.main()
