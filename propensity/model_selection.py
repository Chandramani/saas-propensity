"""Choose the model by cross-validation, not by habit.

Candidates, from simplest to most flexible:

1. prior:          predicts the class shares for everyone. The floor every model must beat.
2. logistic:       multinomial logistic regression, over a few regularization strengths.
3. random_forest:  bagged trees, over a few leaf sizes.
4. gbm:            gradient-boosted trees, over learning rate and depth.

How the choice is made:

- Folds. With a time column, each fold trains on earlier renewal periods and
  validates on the next one, which is how the model will be used. Without one,
  stratified folds keep the outcome mix the same in every fold.
- No leakage across folds. Feature selection is refitted inside every fold on
  that fold's training part only.
- Metric. Log loss, because the output is a likelihood and log loss rewards
  being right about how sure to be, not just about the top label.
- One-standard-error rule. The winner is the simplest candidate whose score is
  within one standard error of the best. A more complex model has to be clearly
  better to be chosen.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import LABELS
from .selection import FeatureSelector


def candidates(seed: int = 0) -> list[tuple[str, object, dict]]:
    """(name, estimator, parameter grid), ordered from simplest to most flexible."""
    return [
        ("prior", DummyClassifier(strategy="prior"), {}),
        ("logistic", make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                   LogisticRegression(max_iter=2000)),
         {"logisticregression__C": [0.1, 1.0, 10.0]}),
        ("random_forest", make_pipeline(SimpleImputer(strategy="median"),
                                        RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)),
         {"randomforestclassifier__min_samples_leaf": [5, 20]}),
        ("gbm", HistGradientBoostingClassifier(max_iter=300, l2_regularization=1.0, early_stopping=True,
                                               validation_fraction=0.15, random_state=seed),
         {"learning_rate": [0.03, 0.1], "max_depth": [2, 3]}),
    ]


def make_folds(labels: pd.Series, periods: pd.Series | None = None, n_splits: int = 4, seed: int = 0):
    """(train positions, validation positions) pairs.

    With `periods`, each fold validates on one of the latest periods and trains
    on everything before it. Otherwise the folds are stratified by label.
    """
    positions = np.arange(len(labels))
    if periods is not None:
        ordered = sorted(pd.Series(periods).dropna().unique())
        folds = [(positions[(periods < period).to_numpy()], positions[(periods == period).to_numpy()])
                 for period in ordered[-n_splits:]]
        usable = [(train, valid) for train, valid in folds
                  if len(train) and len(valid) and labels.iloc[train].nunique() == len(LABELS)]
        if len(usable) >= 2:
            return usable
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(positions, labels))


def select_model(features: pd.DataFrame, labels: pd.Series, periods: pd.Series | None = None,
                 select_features: bool = True, n_splits: int = 4, seed: int = 0) -> dict:
    """Cross-validate every candidate and setting.

    Returns {"name", "estimator" (unfitted, with the chosen settings), "params", "table"}.
    """
    labels = pd.Series(np.asarray(labels), index=features.index)
    grid = [(name, estimator, dict(zip(space, values)))
            for name, estimator, space in candidates(seed)
            for values in product(*space.values())]
    losses = np.zeros((len(grid), 0))
    for train, valid in make_folds(labels, periods, n_splits, seed):
        x_train, x_valid = features.iloc[train], features.iloc[valid]
        y_train, y_valid = labels.iloc[train], labels.iloc[valid]
        if select_features:
            chosen = FeatureSelector(seed=seed).fit(x_train, y_train).selected
            x_train, x_valid = x_train[chosen], x_valid[chosen]
        column = []
        for _, estimator, params in grid:
            model = clone(estimator).set_params(**params).fit(x_train, y_train)
            order = [list(model.classes_).index(label) for label in LABELS]
            column.append(log_loss(y_valid, model.predict_proba(x_valid)[:, order], labels=LABELS))
        losses = np.column_stack([losses, column])

    mean = losses.mean(axis=1)
    error = losses.std(axis=1, ddof=1) / np.sqrt(losses.shape[1])
    best = int(mean.argmin())
    within = [i for i in range(len(grid)) if mean[i] <= mean[best] + error[best]]
    winner = within[0]  # the grid is ordered simplest first
    table = pd.DataFrame({"model": [name for name, _, _ in grid],
                          "settings": [", ".join(f"{k.split('__')[-1]}={v}" for k, v in params.items()) or "-"
                                       for _, _, params in grid],
                          "log_loss": mean.round(4), "std_error": error.round(4),
                          "chosen": [i == winner for i in range(len(grid))]})
    name, estimator, params = grid[winner]
    return {"name": name, "estimator": clone(estimator).set_params(**params), "params": params,
            "folds": losses.shape[1], "table": table}
