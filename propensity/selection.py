"""Feature selection that needs no knowledge of the customer's columns.

Four filters, applied in order. Each dropped feature is recorded with the reason,
so the choice can be reviewed.

1. Near-constant: one value covers almost every account, so there is nothing to learn from.
2. Suspected leakage: the feature alone separates one outcome from the rest
   almost perfectly. Real signals aren't that clean. A column that is, was
   usually filled in after the outcome was known.
3. Relevance: mutual information with the outcome, which also catches effects
   that aren't straight lines. A feature is kept only if it scores above what
   that same feature scores against a shuffled outcome, several times over.
   That is what chance looks like for a feature of its type, and it differs a
   lot between a yes/no flag and a continuous measure.
4. Redundancy: of two features that move together almost exactly, the less
   relevant one is dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

NEAR_CONSTANT_SHARE = 0.995
LEAKAGE_AUC = 0.98
REDUNDANT_CORRELATION = 0.95


class FeatureSelector:
    def __init__(self, min_features: int = 5, null_rounds: int = 5, seed: int = 0):
        self.min_features = min_features
        self.null_rounds = null_rounds
        self.seed = seed
        self.selected: list[str] = []
        self.report: list[dict] = []

    def fit(self, features: pd.DataFrame, labels: pd.Series) -> "FeatureSelector":
        labels = pd.Series(np.asarray(labels), index=features.index)
        filled = features.fillna(features.median()).fillna(0.0)
        status = {name: {"feature": name, "status": "kept", "reason": "", "relevance": 0.0}
                  for name in features.columns}

        def drop(name: str, reason: str) -> None:
            status[name].update(status="dropped", reason=reason)

        def alive() -> list[str]:
            return [name for name in features.columns if status[name]["status"] == "kept"]

        for name in features.columns:
            top_share = filled[name].value_counts(normalize=True).iloc[0]
            if top_share >= NEAR_CONSTANT_SHARE:
                drop(name, f"near-constant: one value on {top_share:.1%} of accounts")

        for name in alive():
            best = max(self._separation(filled[name], labels == label) for label in labels.unique())
            if best >= LEAKAGE_AUC:
                drop(name, f"suspected leakage: separates an outcome almost perfectly on its own (AUC {best:.3f})")

        candidates = alive()
        if candidates:
            discrete = [filled[name].nunique() <= 2 for name in candidates]
            relevance = mutual_info_classif(filled[candidates], labels, discrete_features=discrete,
                                            random_state=self.seed)
            rng = np.random.default_rng(self.seed)
            chance = np.max([
                mutual_info_classif(filled[candidates], rng.permutation(labels.to_numpy()),
                                    discrete_features=discrete, random_state=self.seed + round_)
                for round_ in range(self.null_rounds)], axis=0)
            ranked = sorted(zip(candidates, relevance, chance), key=lambda row: -row[1])
            for position, (name, score, floor) in enumerate(ranked):
                status[name]["relevance"] = round(float(score), 4)
                if score <= floor and position >= self.min_features:
                    drop(name, f"no more informative than chance (relevance {score:.4f}, chance level {floor:.4f})")

        kept = sorted(alive(), key=lambda name: -status[name]["relevance"])
        if len(kept) > 1:
            correlation = filled[kept].corr(method="spearman").abs()
            for position, name in enumerate(kept):
                if status[name]["status"] != "kept":
                    continue
                for other in kept[position + 1:]:
                    if status[other]["status"] == "kept" and correlation.loc[name, other] >= REDUNDANT_CORRELATION:
                        drop(other, f"redundant: moves with {name} (correlation {correlation.loc[name, other]:.2f})")

        self.selected = [name for name in features.columns if status[name]["status"] == "kept"]
        self.report = sorted(status.values(), key=lambda row: (row["status"] != "kept", -row["relevance"]))
        if not self.selected:
            raise ValueError("No usable features were left after selection.")
        return self

    @staticmethod
    def _separation(values: pd.Series, positive: pd.Series) -> float:
        if positive.nunique() < 2 or values.nunique() < 2:
            return 0.5
        auc = roc_auc_score(positive, values)
        return max(auc, 1 - auc)

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        return features[self.selected]
