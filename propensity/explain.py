"""Why an account got its score.

For each feature, the account's value is replaced with the typical (median)
value and the account is scored again. The change in likelihood is that
feature's contribution: "with typical seat utilization, this account's churn
likelihood would be 14 points lower".

This works the same way for any model and any set of columns. It measures one
feature at a time, so it understates features that only matter in combination.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import LABELS
from .model import PropensityModel


def contributions(model: PropensityModel, accounts: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """For each label, a table (accounts x features) of likelihood change caused by each feature."""
    matrix = model.matrix(accounts)
    base = model.likelihoods(matrix)
    result = {label: pd.DataFrame(0.0, index=matrix.index, columns=model.features) for label in LABELS}
    for feature in model.features:
        typical = matrix.copy()
        typical[feature] = model.medians[feature]
        change = base - model.likelihoods(typical)
        for column, label in enumerate(LABELS):
            result[label][feature] = change[:, column]
    return result


def top_drivers(model: PropensityModel, accounts: pd.DataFrame, top: int = 3, min_points: float = 1.0) -> pd.Series:
    """For each account, the features that most raised the likelihood of its predicted outcome."""
    matrix = model.matrix(accounts)
    predicted = np.array(LABELS)[model.likelihoods(matrix).argmax(axis=1)]
    by_label = contributions(model, accounts)
    texts = []
    for position, label in enumerate(predicted):
        row = by_label[label].iloc[position].sort_values(ascending=False)
        parts = [f"{feature} (+{value * 100:.0f} pts)" for feature, value in row.head(top).items()
                 if value * 100 >= min_points]
        texts.append("; ".join(parts) or "no single feature stands out")
    return pd.Series(texts, index=accounts.index, name="top_drivers")


def global_importance(model: PropensityModel, accounts: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Average size of each feature's effect on each outcome's likelihood, in points."""
    by_label = contributions(model, accounts)
    table = pd.DataFrame({label: by_label[label].abs().mean() * 100 for label in LABELS})
    table["overall"] = table.max(axis=1)
    return table.sort_values("overall", ascending=False).head(top).round(1)
