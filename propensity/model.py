"""The model: three calibrated likelihoods per account.

One multiclass model, not three separate ones, so the likelihoods of churn,
flat renewal and upsell add up to 1 for every account.

- "gbm": gradient-boosted trees. Picks up thresholds and interactions (usage
  near a plan limit, low utilization together with a lost champion) and handles
  missing values without imputation.
- "logistic": multinomial logistic regression. Simpler, easier to explain, and
  the baseline the boosted model has to beat to earn its complexity.

- "auto" (the default): cross-validates those and a random forest and picks one.
  See model_selection.py for how.

Whichever is used is wrapped in probability calibration, because the scores are
meant to be read as likelihoods and multiplied by revenue.

`fit` runs the whole chain on the training table: label mapping, processing and
feature extraction, feature selection, model selection, then the final fit. `predict` reuses what
was learned, so a table to be scored goes through identical steps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import LABELS
from .config import DatasetConfig
from .features import FeatureBuilder
from .model_selection import select_model
from .selection import FeatureSelector

HIGH_RISK, MEDIUM_RISK = 0.40, 0.20
MIN_PER_CLASS = 25


def _estimator(kind: str, seed: int):
    if kind == "gbm":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06, max_iter=300,
                                              l2_regularization=1.0, early_stopping=True,
                                              validation_fraction=0.15, random_state=seed)
    if kind == "logistic":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000, C=1.0))
    raise ValueError('kind must be "gbm" or "logistic"')


class PropensityModel:
    def __init__(self, config: DatasetConfig | None = None, kind: str = "auto",
                 select_features: bool = True, seed: int = 0):
        if kind not in ("auto", "gbm", "logistic"):
            raise ValueError('kind must be "auto", "gbm" or "logistic"')
        self.config = config or DatasetConfig()
        self.kind = kind
        self.select_features = select_features
        self.seed = seed
        self.builder = FeatureBuilder(self.config)
        self.selector = FeatureSelector(seed=seed)
        self.model = None
        self.selection: dict | None = None     # the cross-validation comparison, when kind is "auto"
        self.chosen = kind
        self.features: list[str] = []
        self.medians: pd.Series | None = None

    def fit(self, accounts: pd.DataFrame) -> "PropensityModel":
        labels = self.config.labels(accounts)
        counts = labels.value_counts()
        short = [f"{label} ({int(counts.get(label, 0))})" for label in LABELS if counts.get(label, 0) < MIN_PER_CLASS]
        if short:
            raise ValueError(f"Too few examples to train on, need at least {MIN_PER_CLASS} of each: {', '.join(short)}")
        built = self.builder.fit_transform(accounts)
        if self.select_features:
            self.features = self.selector.fit(built, labels).selected
        else:
            self.features = list(built.columns)
        self.medians = built[self.features].median()
        if self.kind == "auto":
            time = self.config.time_column
            periods = accounts[time] if time and time in accounts.columns else None
            self.selection = select_model(built, labels, periods, self.select_features, seed=self.seed)
            estimator, self.chosen = self.selection["estimator"], self.selection["name"]
        else:
            estimator = _estimator(self.kind, self.seed)
        self.model = CalibratedClassifierCV(estimator, method="sigmoid", cv=5)
        self.model.fit(built[self.features], labels)
        return self

    def matrix(self, accounts: pd.DataFrame) -> pd.DataFrame:
        """The processed, selected feature table for these accounts."""
        return self.builder.transform(accounts)[self.features]

    def likelihoods(self, matrix: pd.DataFrame) -> np.ndarray:
        """Likelihoods from a feature table, with columns in the order of LABELS."""
        order = [list(self.model.classes_).index(label) for label in LABELS]
        return self.model.predict_proba(matrix[self.features])[:, order]

    def predict(self, accounts: pd.DataFrame) -> pd.DataFrame:
        """One row per account: the three likelihoods, the most likely outcome and a risk band."""
        scores = self.likelihoods(self.matrix(accounts))
        result = pd.DataFrame({self.config.id_column: accounts[self.config.id_column].to_numpy()})
        for column, label in enumerate(LABELS):
            result[f"{label}_likelihood"] = scores[:, column].round(4)
        result["predicted_outcome"] = np.array(LABELS)[scores.argmax(axis=1)]
        churn = scores[:, 0]
        result["churn_risk"] = np.where(churn >= HIGH_RISK, "high", np.where(churn >= MEDIUM_RISK, "medium", "low"))
        value = self.config.value_column
        if value and value in accounts.columns:
            revenue = pd.to_numeric(accounts[value], errors="coerce").to_numpy()
            result[value] = revenue
            result["revenue_at_risk"] = (revenue * churn).round(0)
        return result
