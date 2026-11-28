"""Measure the model on accounts it has not seen.

The split follows time when the data has a renewal period: train on earlier
renewals, test on the latest ones. A random split lets the model learn from
accounts that renewed after the ones it is tested on, which flatters it.

What is reported, and why:

- Log loss against the prior. The prior predicts the training class shares for
  everyone. A model that can't beat it has learned nothing.
- AUC per outcome: how well the likelihood ranks accounts, one outcome against the rest.
- Precision and recall per outcome, at the most likely label.
- Lift in the top tenth: how much more common the outcome is among the 10% of
  accounts scored highest for it. This is what a team working a ranked list feels.
- Calibration: accounts grouped by predicted likelihood, with the predicted and
  actual rate side by side. If "30% likely to churn" accounts churn 30% of the
  time, the scores can be multiplied by revenue.
- Revenue captured: the share of revenue that actually churned that sat in the
  top fifth of accounts by revenue at risk.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split

from . import LABELS
from .config import DatasetConfig


def split(accounts: pd.DataFrame, config: DatasetConfig, test_periods: int = 2,
          test_share: float = 0.25, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(train, test). By time when there is a time column with enough periods, else stratified."""
    time = config.time_column
    if time and time in accounts.columns:
        periods = sorted(accounts[time].dropna().unique())
        if len(periods) > test_periods:
            latest = set(periods[-test_periods:])
            in_test = accounts[time].isin(latest)
            return accounts[~in_test], accounts[in_test]
    train, test = train_test_split(accounts, test_size=test_share, random_state=seed,
                                   stratify=config.labels(accounts))
    return train, test


def calibration_table(actual: np.ndarray, predicted: np.ndarray, bins: int = 5) -> list[dict]:
    """Accounts in equal-sized groups by predicted likelihood: predicted against actual rate."""
    order = np.argsort(predicted)
    return [{"accounts": int(len(group)), "predicted": round(float(predicted[group].mean()), 3),
             "actual": round(float(actual[group].mean()), 3)}
            for group in np.array_split(order, bins) if len(group)]


def evaluate(labels, scores: np.ndarray, train_labels, revenue=None) -> dict:
    """`scores` has one column per label in the order of LABELS."""
    labels = np.asarray(labels)
    shares = pd.Series(np.asarray(train_labels)).value_counts(normalize=True).reindex(LABELS).fillna(1e-6).to_numpy()
    prior = np.tile(shares / shares.sum(), (len(labels), 1))
    predicted = np.array(LABELS)[scores.argmax(axis=1)]
    precision, recall, _, support = precision_recall_fscore_support(labels, predicted, labels=LABELS, zero_division=0)
    one_hot = np.column_stack([labels == label for label in LABELS]).astype(float)
    report = {"accounts": int(len(labels)),
              "log_loss": round(float(log_loss(labels, scores, labels=LABELS)), 4),
              "prior_log_loss": round(float(log_loss(labels, prior, labels=LABELS)), 4),
              "brier": round(float(((scores - one_hot) ** 2).sum(axis=1).mean()), 4),
              "macro_f1": round(float(f1_score(labels, predicted, labels=LABELS, average="macro", zero_division=0)), 4),
              "accuracy": round(float((predicted == labels).mean()), 4),
              "by_outcome": {}}
    top_tenth = max(1, len(labels) // 10)
    for column, label in enumerate(LABELS):
        actual = one_hot[:, column]
        rate = actual.mean()
        highest = np.argsort(-scores[:, column])[:top_tenth]
        report["by_outcome"][label] = {
            "actual_share": round(float(rate), 3),
            "auc": round(float(roc_auc_score(actual, scores[:, column])), 3) if 0 < rate < 1 else None,
            "precision": round(float(precision[column]), 3), "recall": round(float(recall[column]), 3),
            "lift_top_tenth": round(float(actual[highest].mean() / rate), 2) if rate else None,
            "calibration": calibration_table(actual, scores[:, column])}
    if revenue is not None:
        revenue = np.nan_to_num(np.asarray(revenue, dtype=float))
        lost = revenue * one_hot[:, 0]
        top_fifth = np.argsort(-(revenue * scores[:, 0]))[:max(1, len(labels) // 5)]
        report["churned_revenue_in_top_fifth"] = round(float(lost[top_fifth].sum() / lost.sum()), 3) if lost.sum() else None
    return report


def format_report(report: dict) -> str:
    better = 1 - report["log_loss"] / report["prior_log_loss"]
    lines = [f"Accounts tested: {report['accounts']}",
             f"Log loss: {report['log_loss']} (prior: {report['prior_log_loss']}, {better:.0%} better)",
             f"Macro F1: {report['macro_f1']}   Accuracy: {report['accuracy']}   Brier: {report['brier']}", "",
             f"{'outcome':<14}{'share':>7}{'AUC':>7}{'precision':>11}{'recall':>8}{'lift, top 10%':>15}"]
    for label, row in report["by_outcome"].items():
        lines.append(f"{label:<14}{row['actual_share']:>7.1%}{row['auc']:>7}{row['precision']:>11}"
                     f"{row['recall']:>8}{row['lift_top_tenth']:>15}")
    lines += ["", "Calibration (predicted likelihood -> actual rate, accounts in five equal groups):"]
    for label, row in report["by_outcome"].items():
        pairs = "   ".join(f"{b['predicted']:.2f} -> {b['actual']:.2f}" for b in row["calibration"])
        lines.append(f"  {label:<13} {pairs}")
    if report.get("churned_revenue_in_top_fifth") is not None:
        lines += ["", f"Churned revenue found in the top fifth by revenue at risk: "
                      f"{report['churned_revenue_in_top_fifth']:.0%}"]
    return "\n".join(lines)
