import unittest

import numpy as np
import pandas as pd

from propensity.config import DatasetConfig, labels_from_revenue
from propensity.features import FeatureBuilder, infer_kind
from propensity.selection import FeatureSelector


class KindTests(unittest.TestCase):
    def test_kinds_are_inferred_from_values(self):
        n = 200
        self.assertEqual(infer_kind(pd.Series(np.arange(n) * 1.5)), "numeric")
        self.assertEqual(infer_kind(pd.Series([str(i) for i in range(n)])), "numeric")
        self.assertEqual(infer_kind(pd.Series(["yes", "no", None] * 50)), "binary")
        self.assertEqual(infer_kind(pd.Series([0, 1] * 100)), "binary")
        self.assertEqual(infer_kind(pd.Series([True, False] * 100)), "binary")
        self.assertEqual(infer_kind(pd.Series(pd.date_range("2024-01-01", periods=n).astype(str))), "date")
        self.assertEqual(infer_kind(pd.Series(["Retail", "Software", "Health"] * 60)), "categorical")
        self.assertEqual(infer_kind(pd.Series([f"note number {i} about the account" for i in range(n)])), "identifier")
        self.assertEqual(infer_kind(pd.Series(["same"] * n)), "constant")
        self.assertEqual(infer_kind(pd.Series([None] * n, dtype=object)), "constant")


def table():
    n = 300
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "cust": [f"C{i}" for i in range(n)],
        "result": rng.choice(["Lost", "Renewed", "Expanded"], n),
        "mrr": np.exp(rng.normal(7, 1.5, n)).round(2),
        "seats": rng.integers(5, 200, n),
        "seats_used": rng.integers(1, 5, n),
        "addon": rng.choice(["yes", "no"], n),
        "signup_date": pd.to_datetime("2023-01-01") + pd.to_timedelta(rng.integers(0, 600, n), unit="D"),
        "segment": rng.choice(["SMB", "Mid", "Ent", "Edu"], n, p=[0.6, 0.3, 0.095, 0.005]),
        "survey": np.where(rng.random(n) < 0.3, np.nan, rng.normal(30, 20, n)),
        "notes": [f"free text {i}" for i in range(n)],
        "cancel_reason": rng.choice(["price", "none"], n),
        "all_same": 1,
    })


CONFIG = DatasetConfig(id_column="cust", outcome_column="result", value_column="mrr",
                       label_map={"Lost": "churn", "Renewed": "flat_renewal", "Expanded": "upsell"},
                       ratios={"seat_use": ["seats_used", "seats"]})


class FeatureBuilderTests(unittest.TestCase):
    def setUp(self):
        self.data = table()
        self.builder = FeatureBuilder(CONFIG)
        self.features = self.builder.fit_transform(self.data)
        self.actions = {row["column"]: row for row in self.builder.report}

    def test_every_output_is_numeric_and_ids_and_outcome_are_left_out(self):
        self.assertTrue(all(dtype == float for dtype in self.features.dtypes))
        self.assertFalse({"cust", "result", "notes", "all_same"} & set(self.features.columns))
        self.assertEqual(self.actions["notes"]["kind"], "identifier")
        self.assertEqual(self.actions["all_same"]["kind"], "constant")

    def test_column_named_like_an_outcome_is_refused(self):
        self.assertEqual(self.actions["cancel_reason"]["kind"], "refused")
        self.assertFalse(any(name.startswith("cancel_reason") for name in self.features.columns))

    def test_each_kind_is_encoded(self):
        self.assertEqual(set(self.features["addon"].unique()), {0.0, 1.0})
        self.assertIn("days_since_signup_date", self.features.columns)
        self.assertGreaterEqual(self.features["days_since_signup_date"].min(), 0)
        self.assertTrue({"segment=smb", "segment=mid", "segment=ent", "segment=other"} <= set(self.features.columns))
        self.assertNotIn("segment=edu", self.features.columns)  # too rare for its own column
        self.assertAlmostEqual(self.features["segment=other"].mean(), (self.data["segment"] == "Edu").mean())

    def test_missing_values_are_kept_and_flagged(self):
        self.assertEqual(self.features["survey"].isna().sum(), self.data["survey"].isna().sum())
        self.assertTrue((self.features["survey_missing"] == self.data["survey"].isna()).all())
        self.assertNotIn("seats_missing", self.features.columns)

    def test_skewed_columns_go_to_a_log_scale_and_ratios_are_added(self):
        self.assertTrue(self.builder.plan["mrr"]["log"])
        self.assertFalse(self.builder.plan["seats"]["log"])
        self.assertIn("seat_use", self.features.columns)
        self.assertLessEqual(self.features["seat_use"].max(), 1.0)

    def test_new_data_is_processed_with_what_was_learned_in_training(self):
        new = self.data.head(3).copy()
        new["mrr"] = [1e12, 5.0, 5.0]                       # far outside the training range
        new["segment"] = ["Government", "SMB", None]        # a value never seen in training
        new["signup_date"] = pd.to_datetime("2030-01-01")   # later than any training date
        out = self.builder.transform(new)
        self.assertEqual(list(out.columns), self.builder.feature_names)
        self.assertLessEqual(out["mrr"].iloc[0], np.log1p(self.builder.plan["mrr"]["high"]) + 1e-9)
        self.assertEqual(out["segment=other"].tolist(), [1.0, 0.0, 0.0])
        self.assertLess(out["days_since_signup_date"].iloc[0], 0)

    def test_scoring_data_missing_a_trained_column_is_an_error(self):
        with self.assertRaises(ValueError):
            self.builder.transform(self.data.drop(columns=["seats"]))

    def test_extra_columns_at_scoring_time_are_ignored(self):
        extra = self.data.assign(brand_new=1.0)
        self.assertEqual(list(self.builder.transform(extra).columns), self.builder.feature_names)


class ConfigTests(unittest.TestCase):
    def test_labels_are_mapped_and_unknown_values_are_an_error(self):
        data = table()
        self.assertEqual(set(CONFIG.labels(data)), {"churn", "flat_renewal", "upsell"})
        with self.assertRaises(ValueError):
            CONFIG.labels(data.assign(result="Paused"))
        with self.assertRaises(ValueError):
            DatasetConfig().labels(data)

    def test_labels_from_revenue(self):
        result = labels_from_revenue([100, 100, 100, 100, 100], [0, 100, 102, 104, 60])
        self.assertEqual(list(result), ["churn", "flat_renewal", "flat_renewal", "upsell", "flat_renewal"])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        n = 1500
        labels = rng.choice(["churn", "flat_renewal", "upsell"], n, p=[0.25, 0.5, 0.25])
        signal = (labels == "churn") * 1.2 + rng.normal(0, 1, n)
        self.labels = pd.Series(labels)
        self.features = pd.DataFrame({
            "signal": signal,
            "signal_copy": signal * 2 + 0.001 * rng.normal(0, 1, n),
            "weak_flag": ((labels == "upsell") & (rng.random(n) < 0.6) | (rng.random(n) < 0.1)).astype(float),
            "noise": rng.normal(0, 1, n),
            "noise_flag": rng.integers(0, 2, n).astype(float),
            "almost_constant": (rng.random(n) < 0.002).astype(float),
            "leak": (labels == "churn").astype(float) + rng.normal(0, 0.01, n),
        })
        self.selector = FeatureSelector(min_features=1).fit(self.features, self.labels)
        self.why = {row["feature"]: row["reason"] for row in self.selector.report}

    def test_real_signals_are_kept(self):
        self.assertEqual(len({"signal", "signal_copy"} & set(self.selector.selected)), 1)
        self.assertIn("weak_flag", self.selector.selected)

    def test_each_filter_drops_what_it_should_and_says_why(self):
        self.assertIn("near-constant", self.why["almost_constant"])
        self.assertIn("suspected leakage", self.why["leak"])
        self.assertIn("chance", self.why["noise"])
        self.assertIn("chance", self.why["noise_flag"])
        twin = ({"signal", "signal_copy"} - set(self.selector.selected)).pop()
        self.assertIn("redundant", self.why[twin])  # of two near-identical features, one goes
        self.assertEqual(len(self.selector.selected), 2)

    def test_transform_returns_only_selected_columns(self):
        self.assertEqual(list(self.selector.transform(self.features).columns), self.selector.selected)

    def test_nothing_usable_is_an_error(self):
        constant = pd.DataFrame({"a": np.zeros(100)})
        with self.assertRaises(ValueError):
            FeatureSelector(min_features=0).fit(constant, pd.Series(["churn", "upsell"] * 50))


if __name__ == "__main__":
    unittest.main()
