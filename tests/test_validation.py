"""Checks for star-level evaluation and the false-alarm budget."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from allium.validation import calibrate, oof_scores, star_flags
from allium.vet import FEATURES


class ValidationTests(unittest.TestCase):
    def test_max_per_control_and_same_star_in_two_sets(self):
        data = pd.DataFrame(
            [
                ("inj1", 1, 10, 0.99, 1),
                ("inv", 1, 10, 0.95, 0),
                ("inv", 1, 10, 0.94, 0),
                ("scr1", 1, 7, 0.90, 0),
                ("inv", 2, 6, 0.98, 0),
            ],
            columns=["set", "kic", "cr", "score", "y"],
        )
        threshold = calibrate(data, "score", 1412, 0.0013, 7)
        self.assertEqual(threshold, np.nextafter(0.90, np.inf))
        flags = star_flags(data, "score", threshold, 7)
        self.assertEqual(flags.rec.sum(), 1)
        self.assertEqual(flags.loc[flags["set"] != "inj1", "any_dec"].sum(), 1)

    def test_tied_top_controls_must_both_be_rejected(self):
        data = pd.DataFrame(dict(kic=[1, 2], set=["inv", "inv"], cr=[8, 8], score=[0.9, 0.9]))
        self.assertGreater(calibrate(data, "score", 1412, 0.0013, 7), 0.9)

    def test_all_candidates_of_one_star_share_a_fold(self):
        ids = np.arange(20)
        inj = pd.DataFrame({feature: ids for feature in FEATURES}).assign(kic=ids, y=1)
        neg = pd.concat([inj, inj], ignore_index=True).assign(y=0)
        seen = []

        class Model:
            def __init__(self, x, y):
                self.train = set(x[:, 0])

            def predict_proba(self, x):
                if self.train.intersection(x[:, 0]):
                    raise AssertionError("Training star in validation fold")
                seen.extend(x[:, 0])
                return np.full((len(x), 2), 0.5)

        with patch("allium.validation.fit", Model):
            scored = oof_scores(inj, neg, seed=3)
        self.assertTrue(scored.score.eq(0.5).all())
        self.assertCountEqual(seen, list(ids) * 3)
