"""What the pipeline needs to be told about a customer's table. Everything else it works out.

A config names the few columns with a special role and maps the customer's own
outcome values to the three standard labels. Column types, cleaning, encoding
and feature selection are inferred from the data, so the same code runs on any
customer's export.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import LABELS


@dataclass
class DatasetConfig:
    id_column: str = "account_id"
    outcome_column: str = "outcome"
    value_column: str | None = "arr"          # recurring revenue; used as a feature and to size risk
    time_column: str | None = None            # renewal period; used to split train and test, never as a feature
    label_map: dict = field(default_factory=dict)   # customer's outcome value -> churn / flat_renewal / upsell
    exclude: list = field(default_factory=list)     # columns to ignore
    ratios: dict = field(default_factory=dict)      # new feature name -> [numerator column, denominator column]
    reference_date: str | None = None         # date columns become "days before this"; default: latest date seen

    @classmethod
    def from_json(cls, path: str | Path) -> "DatasetConfig":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def reserved(self) -> set:
        """Columns that are never features."""
        return {self.id_column, self.outcome_column, self.time_column, *self.exclude} - {None}

    def labels(self, table: pd.DataFrame) -> pd.Series:
        """The outcome column translated to the standard labels."""
        if self.outcome_column not in table.columns:
            raise ValueError(f"No outcome column {self.outcome_column!r}. Training needs one.")
        raw = table[self.outcome_column]
        mapped = raw.map(lambda value: self.label_map.get(value, self.label_map.get(str(value), value)))
        unknown = sorted({str(v) for v in mapped.dropna().unique()} - set(LABELS))
        if unknown or mapped.isna().any():
            raise ValueError(f"Outcome values that don't map to {LABELS}: {unknown or ['(missing)']}. "
                             "Add them to label_map.")
        return mapped.astype(str)


def labels_from_revenue(before, after, tolerance: float = 0.03) -> np.ndarray:
    """Derive the label from recurring revenue before and after renewal.

    Nothing after renewal is churn. More than `tolerance` above the old amount
    is upsell. Everything else, including a smaller renewal, is flat_renewal.
    """
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    return np.where(after <= 0, "churn", np.where(after > before * (1 + tolerance), "upsell", "flat_renewal"))
