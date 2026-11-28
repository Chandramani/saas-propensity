import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from propensity import LABELS
from propensity.__main__ import main
from propensity.config import DatasetConfig
from propensity.data import COLUMNS, DATA_DICTIONARY, generate_accounts
from propensity.evaluate import calibration_table, evaluate, format_report, split
from propensity.explain import contributions, global_importance, top_drivers
from propensity.model import PropensityModel
from propensity.model_selection import make_folds, select_model

CONFIG = DatasetConfig(time_column="renewal_quarter",
                       ratios={"seat_utilization": ["seats_active", "seats_purchased"]})


class DataTests(unittest.TestCase):
    def test_same_seed_gives_same_data_and_every_column_is_documented(self):
        first, second = generate_accounts(300, seed=1), generate_accounts(300, seed=1)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(set(first.columns), set(COLUMNS) | {"account_id", "renewal_quarter", "outcome"})
        self.assertEqual({group for group, _, _ in DATA_DICTIONARY.values()},
                         {"Firmographics", "Contract and billing", "Adoption and usage", "Onboarding and training",
                          "Support", "Surveys and feedback", "Relationship", "Conversation signals"})

    def test_all_three_outcomes_occur_and_seats_are_consistent(self):
        data = generate_accounts(3000)
        shares = data["outcome"].value_counts(normalize=True)
        self.assertEqual(set(shares.index), set(LABELS))
        self.assertTrue((shares > 0.1).all())
        self.assertTrue((data["seats_active"] <= data["seats_purchased"]).all())
        self.assertTrue((data["p1_tickets_90d"] <= data["support_tickets_90d"]).all())


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = generate_accounts(2400, seed=11)
        cls.train, cls.test = split(cls.data, CONFIG)
        cls.model = PropensityModel(CONFIG, kind="logistic").fit(cls.train)
        cls.scores = cls.model.likelihoods(cls.model.matrix(cls.test))

    def test_split_follows_time(self):
        self.assertLess(self.train["renewal_quarter"].max(), self.test["renewal_quarter"].min())
        self.assertEqual(self.test["renewal_quarter"].nunique(), 2)

    def test_split_is_stratified_without_a_time_column(self):
        train, test = split(self.data, DatasetConfig())
        self.assertAlmostEqual(len(test) / len(self.data), 0.25, places=2)
        self.assertAlmostEqual((train["outcome"] == "churn").mean(), (test["outcome"] == "churn").mean(), places=2)

    def test_likelihoods_sum_to_one_and_output_has_the_expected_columns(self):
        np.testing.assert_allclose(self.scores.sum(axis=1), 1.0, atol=1e-6)
        result = self.model.predict(self.test)
        self.assertEqual(list(result.columns),
                         ["account_id", "churn_likelihood", "flat_renewal_likelihood", "upsell_likelihood",
                          "predicted_outcome", "churn_risk", "arr", "revenue_at_risk"])
        self.assertTrue(set(result["predicted_outcome"]) <= set(LABELS))
        high = result[result["churn_risk"] == "high"]
        self.assertTrue((high["churn_likelihood"] >= 0.40).all())
        np.testing.assert_allclose(result["revenue_at_risk"], (result["arr"] * self.scores[:, 0]).round(0))

    def test_reserved_columns_never_become_features(self):
        self.assertFalse({"account_id", "outcome", "renewal_quarter"} & set(self.model.builder.feature_names))
        self.assertLess(len(self.model.features), len(self.model.builder.feature_names))

    def test_model_beats_the_prior_and_ranks_churn_and_upsell(self):
        report = evaluate(CONFIG.labels(self.test), self.scores, CONFIG.labels(self.train), self.test["arr"])
        self.assertLess(report["log_loss"], 0.85 * report["prior_log_loss"])
        self.assertGreater(report["by_outcome"]["churn"]["auc"], 0.75)
        self.assertGreater(report["by_outcome"]["upsell"]["auc"], 0.75)
        self.assertGreater(report["by_outcome"]["churn"]["lift_top_tenth"], 2.0)
        self.assertGreater(report["churned_revenue_in_top_fifth"], 0.4)
        self.assertIn("Calibration", format_report(report))

    def test_likelihoods_are_calibrated_enough_to_read_as_rates(self):
        actual = (CONFIG.labels(self.test) == "churn").to_numpy().astype(float)
        table = calibration_table(actual, self.scores[:, 0])
        self.assertEqual(sum(row["accounts"] for row in table), len(self.test))
        self.assertTrue(all(abs(row["predicted"] - row["actual"]) < 0.15 for row in table))
        self.assertLess(table[0]["actual"], table[-1]["actual"])

    def test_scoring_needs_no_outcome_column(self):
        open_accounts = self.test.drop(columns=["outcome"])
        np.testing.assert_allclose(self.model.likelihoods(self.model.matrix(open_accounts)), self.scores)

    def test_too_few_examples_of_an_outcome_is_an_error(self):
        few = self.train[self.train["outcome"] != "upsell"]
        with self.assertRaises(ValueError):
            PropensityModel(CONFIG, kind="logistic").fit(few)

    def test_drivers_point_at_the_planted_causes(self):
        risky = self.test.head(40).copy()
        risky["champion_left"], risky["late_payments_12m"], risky["competitor_mentions_90d"] = 1, 3, 2
        changed = contributions(self.model, risky)["churn"]
        self.assertGreater(changed["champion_left"].mean(), 0)
        self.assertGreater(changed["late_payments_12m"].mean(), 0)
        drivers = top_drivers(self.model, risky)
        self.assertEqual(len(drivers), 40)
        self.assertTrue(drivers.str.contains("pts").any())
        importance = global_importance(self.model, self.test.head(200))
        self.assertEqual(list(importance.columns), LABELS + ["overall"])
        self.assertTrue(importance["overall"].is_monotonic_decreasing)


class ModelSelectionTests(unittest.TestCase):
    def test_time_folds_train_only_on_earlier_periods(self):
        periods = pd.Series(["Q1"] * 30 + ["Q2"] * 30 + ["Q3"] * 30 + ["Q4"] * 30)
        labels = pd.Series(LABELS * 40)
        folds = make_folds(labels, periods, n_splits=3)
        self.assertEqual(len(folds), 3)
        for train, valid in folds:
            self.assertLess(periods.iloc[train].max(), periods.iloc[valid].min())

    def test_stratified_folds_without_periods(self):
        labels = pd.Series(["churn"] * 20 + ["flat_renewal"] * 60 + ["upsell"] * 20)
        folds = make_folds(labels, None, n_splits=4)
        self.assertEqual(len(folds), 4)
        for _, valid in folds:
            self.assertEqual((labels.iloc[valid] == "churn").sum(), 5)

    def test_cross_validation_picks_a_real_model_over_the_prior(self):
        data = generate_accounts(1500, seed=5)
        model = PropensityModel(CONFIG, kind="auto").fit(data)
        table = model.selection["table"]
        self.assertEqual(int(table["chosen"].sum()), 1)
        self.assertEqual(set(table["model"]), {"prior", "logistic", "random_forest", "gbm"})
        self.assertNotEqual(model.chosen, "prior")
        prior = float(table.loc[table["model"] == "prior", "log_loss"].iloc[0])
        chosen = table[table["chosen"]].iloc[0]
        self.assertLess(chosen["log_loss"], prior)
        best = table.loc[table["log_loss"].idxmin()]
        self.assertLessEqual(chosen["log_loss"], best["log_loss"] + best["std_error"])  # one-standard-error rule

    def test_simplest_model_within_one_standard_error_wins(self):
        rng = np.random.default_rng(0)
        features = pd.DataFrame(rng.normal(0, 1, (600, 4)), columns=list("abcd"))
        labels = pd.Series(rng.choice(LABELS, 600))  # no signal at all
        chosen = select_model(features, labels, select_features=False, n_splits=3)
        self.assertEqual(chosen["name"], "prior")


def other_customer(n=1500):
    """The same kind of business with a different export: other names, types and outcome values."""
    base = generate_accounts(n, seed=21)
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "customer": base["account_id"].str.replace("ACC", "CUST"),
        "status_at_renewal": base["outcome"].map({"churn": "Lost", "flat_renewal": "Renewed", "upsell": "Expanded"}),
        "mrr_usd": (base["arr"] / 12).round(2).astype(str),                  # numbers stored as text
        "licences": base["seats_purchased"], "licences_in_use": base["seats_active"],
        "capacity_used": base["usage_vs_limit"], "modules_live": base["features_adopted"],
        "last_seen": (pd.Timestamp("2026-01-01") - pd.to_timedelta(base["days_since_last_login"], unit="D")).dt.strftime("%Y-%m-%d"),
        "has_sponsor": base["exec_sponsor"].map({1: "Yes", 0: "No"}),
        "champion_departed": base["champion_left"].astype(bool),
        "overdue_invoices": base["late_payments_12m"], "sev1_cases": base["p1_tickets_90d"],
        "satisfaction": base["csat_score"], "tier": base["plan"].str.upper(),
        "crm_notes": [f"note {i}" for i in range(n)], "data_centre": "eu-west",
        "cancellation_date": np.where(base["outcome"] == "churn", "2026-03-01", None),
        "renewal_invoice_total": np.where(base["outcome"] == "churn", 0.0, base["arr"]) + rng.normal(0, 1, n),
    })


class OtherCustomerTests(unittest.TestCase):
    def test_same_code_handles_a_differently_shaped_table(self):
        data = other_customer()
        config = DatasetConfig(id_column="customer", outcome_column="status_at_renewal", value_column="mrr_usd",
                               label_map={"Lost": "churn", "Renewed": "flat_renewal", "Expanded": "upsell"},
                               ratios={"licence_use": ["licences_in_use", "licences"]})
        train, test = split(data, config)
        model = PropensityModel(config, kind="logistic").fit(train)
        actions = {row["column"]: row for row in model.builder.report}
        self.assertEqual(actions["mrr_usd"]["kind"], "numeric")
        self.assertEqual(actions["last_seen"]["kind"], "date")
        self.assertEqual(actions["has_sponsor"]["kind"], "binary")
        self.assertEqual(actions["champion_departed"]["kind"], "binary")
        self.assertEqual(actions["tier"]["kind"], "categorical")
        self.assertEqual(actions["crm_notes"]["kind"], "identifier")
        self.assertEqual(actions["data_centre"]["kind"], "constant")
        self.assertEqual(actions["cancellation_date"]["kind"], "refused")          # caught by its name
        leak = next(row for row in model.selector.report if row["feature"] == "renewal_invoice_total")
        self.assertIn("suspected leakage", leak["reason"])                         # caught by its behaviour
        self.assertNotIn("renewal_invoice_total", model.features)

        scores = model.likelihoods(model.matrix(test))
        report = evaluate(config.labels(test), scores, config.labels(train))
        self.assertLess(report["log_loss"], 0.9 * report["prior_log_loss"])
        result = model.predict(test)
        self.assertIn("customer", result.columns)
        self.assertIn("revenue_at_risk", result.columns)


class CommandLineTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([str(a) for a in argv])
        return status, out.getvalue(), err.getvalue()

    def test_generate_evaluate_and_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            self.assertEqual(self.run_cli("generate", "--out", tmp / "all.csv", "--rows", 1500)[0], 0)
            data = pd.read_csv(tmp / "all.csv")
            status, out, _ = self.run_cli("evaluate", "--data", tmp / "all.csv", "--model", "logistic",
                                          "--config", "examples/sample_config.json")
            self.assertEqual(status, 0)
            for expected in ("Data processing:", "Features:", "Model used: logistic", "Log loss:", "Calibration"):
                self.assertIn(expected, out)

            history, open_accounts = data.iloc[:1200], data.iloc[1200:].drop(columns=["outcome"])
            history.to_csv(tmp / "history.csv", index=False)
            open_accounts.to_csv(tmp / "open.csv", index=False)
            status, out, _ = self.run_cli("score", "--train", tmp / "history.csv", "--score", tmp / "open.csv",
                                          "--out", tmp / "scores.csv", "--model", "logistic",
                                          "--config", "examples/sample_config.json")
            self.assertEqual(status, 0)
            scores = pd.read_csv(tmp / "scores.csv")
            self.assertEqual(len(scores), 300)
            self.assertIn("top_drivers", scores.columns)
            self.assertTrue(scores["revenue_at_risk"].is_monotonic_decreasing)
            total = scores[[f"{label}_likelihood" for label in LABELS]].sum(axis=1)
            np.testing.assert_allclose(total, 1.0, atol=1e-3)

    def test_bad_input_is_reported_not_raised(self):
        status, _, err = self.run_cli("evaluate", "--data", "no_such_file.csv")
        self.assertEqual(status, 2)
        self.assertIn("Error", err)


if __name__ == "__main__":
    unittest.main()
