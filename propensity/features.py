"""Data processing and feature extraction that works on any customer's table.

`FeatureBuilder.fit` looks at the training table and decides, column by column,
what it is and how to turn it into numbers. `transform` then applies exactly
those decisions to any later table, so training data and scoring data are
treated the same way and nothing is learned from the data being scored.

What it infers for each column:

| Kind        | How it's recognised                                  | What it becomes                          |
|-------------|------------------------------------------------------|------------------------------------------|
| numeric     | numbers, or text that parses as numbers              | clipped to the 1st-99th percentile; log scale if heavily skewed |
| binary      | two values such as 0/1, yes/no, true/false           | 0 or 1                                   |
| date        | dates, or text that parses as dates                  | days before the reference date           |
| categorical | text with a limited number of distinct values        | one column per common value, rare ones grouped as "other" |
| dropped     | identifiers, free text, constants, empty columns     | nothing                                  |

Missing values are kept as missing and get a "<column>_missing" flag. An account
that never answered a survey is telling you something, and a filled-in average
would hide it.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .config import DatasetConfig

TRUE_WORDS, FALSE_WORDS = {"1", "true", "yes", "y", "t"}, {"0", "false", "no", "n", "f"}
MAX_LEVELS = 12            # at most this many values of a categorical get their own column
MIN_LEVEL_SHARE = 0.01     # values rarer than this are grouped as "other"
MISSING_FLAG_SHARE = 0.01  # add a missing flag when at least this share is missing
LEAKY_WORDS = ("outcome", "churned", "cancel", "renewed", "renewal_result", "upsold", "closed_won",
               "closed_lost", "lost_reason", "termination")


def _slug(value) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in str(value).strip().lower()).strip("_") or "blank"


def _as_binary(series: pd.Series) -> pd.Series | None:
    """The column as 0/1 with missing kept, or None if it isn't a two-valued flag."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(float)
    words = series.dropna().map(lambda v: str(v).strip().lower().removesuffix(".0"))
    if words.empty or not set(words.unique()) <= TRUE_WORDS | FALSE_WORDS:
        return None
    return series.map(lambda v: np.nan if pd.isna(v) else float(str(v).strip().lower().removesuffix(".0") in TRUE_WORDS))


def _parse_share(parsed: pd.Series, original: pd.Series) -> float:
    present = original.notna().sum()
    return parsed.notna().sum() / present if present else 0.0


def infer_kind(series: pd.Series) -> str:
    """One of: numeric, binary, date, categorical, constant, identifier."""
    present = series.dropna()
    if present.nunique() <= 1:
        return "constant"
    if _as_binary(series) is not None:
        return "binary"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "date"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    if _parse_share(pd.to_numeric(series, errors="coerce"), series) >= 0.95:
        return "numeric"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_dates = pd.to_datetime(series, errors="coerce", format="mixed")
    if _parse_share(as_dates, series) >= 0.95:
        return "date"
    distinct = present.nunique()
    if distinct <= MAX_LEVELS or distinct / len(present) <= 0.05:
        return "categorical"
    return "identifier"


def _to_dates(series: pd.Series) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pd.to_datetime(series, errors="coerce", format="mixed")


class FeatureBuilder:
    def __init__(self, config: DatasetConfig | None = None):
        self.config = config or DatasetConfig()
        self.plan: dict[str, dict] = {}       # column -> how to process it
        self.report: list[dict] = []          # one row per input column: kind and what was done
        self.feature_names: list[str] = []

    def _with_ratios(self, table: pd.DataFrame) -> pd.DataFrame:
        table = table.copy()
        for name, (numerator, denominator) in self.config.ratios.items():
            if numerator in table.columns and denominator in table.columns:
                bottom = pd.to_numeric(table[denominator], errors="coerce")
                table[name] = pd.to_numeric(table[numerator], errors="coerce") / bottom.where(bottom > 0)
        return table

    def fit(self, table: pd.DataFrame) -> "FeatureBuilder":
        table = self._with_ratios(table)
        self.plan, self.report = {}, []
        reference = pd.Timestamp(self.config.reference_date) if self.config.reference_date else None
        for column in table.columns:
            if column in self.config.reserved():
                continue
            series = table[column]
            if any(word in column.lower() for word in LEAKY_WORDS):
                self.report.append({"column": column, "kind": "refused",
                                    "action": "dropped: the name suggests it records the outcome"})
                continue
            kind = infer_kind(series)
            missing = float(series.isna().mean())
            step = {"kind": kind, "flag_missing": missing >= MISSING_FLAG_SHARE}
            if kind in ("constant", "identifier"):
                why = "one value only" if kind == "constant" else "an identifier or free text"
                self.report.append({"column": column, "kind": kind, "action": f"dropped: {why}"})
                continue
            if kind == "numeric":
                values = pd.to_numeric(series, errors="coerce")
                step["low"], step["high"] = (float(v) for v in values.quantile([0.01, 0.99]))
                step["log"] = bool(values.min() >= 0 and values.skew() > 2.0)
                action = "clipped to 1st-99th percentile" + (", log scale" if step["log"] else "")
            elif kind == "date":
                dates = _to_dates(series)
                step["reference"] = reference or dates.max()
                action = "days before " + str(step["reference"].date())
            elif kind == "categorical":
                shares = series.dropna().astype(str).value_counts(normalize=True)
                step["levels"] = list(shares[shares >= MIN_LEVEL_SHARE].index[:MAX_LEVELS])
                grouped = len(shares) - len(step["levels"])
                action = f"{len(step['levels'])} value columns" + (f", {grouped} rare values as other" if grouped else "")
            else:
                action = "0 or 1"
            if step["flag_missing"]:
                action += f", missing flag ({missing:.0%} missing)"
            self.plan[column] = step
            self.report.append({"column": column, "kind": kind, "action": action})
        self.feature_names = list(self.transform(table.head(5)).columns)
        return self

    def transform(self, table: pd.DataFrame) -> pd.DataFrame:
        absent = [c for c in self.plan if c not in table.columns and c not in self.config.ratios]
        if absent:
            raise ValueError(f"Columns the model was trained on are missing: {absent}")
        table = self._with_ratios(table)
        out = {}
        for column, step in self.plan.items():
            series = table[column]
            if step["kind"] == "numeric":
                values = pd.to_numeric(series, errors="coerce").clip(step["low"], step["high"])
                out[column] = np.log1p(values) if step["log"] else values
            elif step["kind"] == "binary":
                flag = _as_binary(series)
                out[column] = flag if flag is not None else pd.Series(np.nan, index=series.index)
            elif step["kind"] == "date":
                out[f"days_since_{column}"] = (step["reference"] - _to_dates(series)).dt.days.astype(float)
            else:
                text = series.astype(str).where(series.notna())
                for level in step["levels"]:
                    out[f"{column}={_slug(level)}"] = (text == level).astype(float)
                out[f"{column}=other"] = (text.notna() & ~text.isin(step["levels"])).astype(float)
            if step["flag_missing"]:
                out[f"{column}_missing"] = series.isna().astype(float)
        return pd.DataFrame(out, index=table.index).astype(float)

    def fit_transform(self, table: pd.DataFrame) -> pd.DataFrame:
        return self.fit(table).transform(table)
