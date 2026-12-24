import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from pyhealth.datasets import ChestXray14Dataset


class TestChestXray14ListingCache(unittest.TestCase):
    def test_saved_listing_gives_the_same_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            for name in ("a.png", "b.png"):
                (root / "images" / name).touch()
            rows = [{"Image Index": n, "Finding Labels": "Hernia", "Follow-up #": 0, "Patient ID": i}
                    for i, n in enumerate(("a.png", "b.png", "missing.png"))]
            pd.DataFrame(rows).to_csv(root / "labels.csv", index=False)
            dataset = ChestXray14Dataset.__new__(ChestXray14Dataset)
            dataset._image_path = str(root / "images")
            dataset._label_path = str(root / "labels.csv")
            dataset.classes = ["hernia"]

            plain = dataset._index_data(str(root))
            with mock.patch.dict(os.environ, {"PYHEALTH_LISTING_CACHE": str(root / "cache")}):
                first = dataset._index_data(str(root))
                (root / "images" / "missing.png").touch()
                second = dataset._index_data(str(root))

            pd.testing.assert_frame_equal(plain, first)
            pd.testing.assert_frame_equal(first, second)
            self.assertEqual(len(list((root / "cache").glob("*.txt"))), 1)


if __name__ == "__main__":
    unittest.main()
