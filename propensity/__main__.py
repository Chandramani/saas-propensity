"""Command line.

    python -m propensity generate --out accounts.csv
    python -m propensity evaluate --data accounts.csv --config examples/sample_config.json
    python -m propensity score --train history.csv --score open.csv --config my_config.json --out scores.csv

`generate` writes the synthetic sample data. `evaluate` trains on earlier
renewals, tests on later ones and prints every step's report. `score` trains on
accounts with known outcomes and writes likelihoods for accounts without.
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import DatasetConfig
from .data import generate_accounts
from .evaluate import evaluate, format_report, split
from .explain import global_importance, top_drivers
from .model import PropensityModel


def describe(model: PropensityModel) -> str:
    kinds = pd.Series([row["kind"] for row in model.builder.report]).value_counts()
    lines = ["Data processing: " + ", ".join(f"{count} {kind}" for kind, count in kinds.items()) + " columns"]
    lines += [f"  {row['column']}: {row['action']}" for row in model.builder.report
              if row["kind"] in ("refused", "identifier", "constant")]
    dropped = [row for row in model.selector.report if row["status"] == "dropped"]
    lines.append(f"Features: {len(model.builder.feature_names)} extracted, {len(model.features)} selected, "
                 f"{len(dropped)} dropped")
    reasons = pd.Series([row["reason"].split(":")[0].split(" (")[0] for row in dropped]).value_counts()
    lines += [f"  {count} dropped as {reason}" for reason, count in reasons.items()]
    if model.selection:
        lines += ["", f"Model selection ({model.selection['folds']} folds, lower log loss is better):",
                  model.selection["table"].to_string(index=False)]
    lines.append(f"Model used: {model.chosen}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m propensity", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="write synthetic sample accounts")
    generate.add_argument("--out", required=True)
    generate.add_argument("--rows", type=int, default=6000)
    generate.add_argument("--seed", type=int, default=7)
    for name, text in (("evaluate", "train on earlier renewals, test on later ones"),
                       ("score", "train on known outcomes, score open accounts")):
        command = commands.add_parser(name, help=text)
        command.add_argument("--config", help="JSON file describing the table; defaults suit the sample data")
        command.add_argument("--model", choices=["auto", "gbm", "logistic"], default="auto")
        command.add_argument("--no-feature-selection", action="store_true")
    commands.choices["evaluate"].add_argument("--data", required=True)
    commands.choices["score"].add_argument("--train", required=True)
    commands.choices["score"].add_argument("--score", required=True)
    commands.choices["score"].add_argument("--out", required=True)
    args = parser.parse_args(argv)

    if args.command == "generate":
        generate_accounts(args.rows, args.seed).to_csv(args.out, index=False)
        print(f"Wrote {args.rows} accounts to {args.out}")
        return 0

    try:
        config = DatasetConfig.from_json(args.config) if args.config else DatasetConfig()
        model = PropensityModel(config, args.model, not args.no_feature_selection)
        if args.command == "evaluate":
            train, test = split(pd.read_csv(args.data), config)
            model.fit(train)
            revenue = test[config.value_column] if config.value_column in test.columns else None
            scores = model.likelihoods(model.matrix(test))
            print(f"Trained on {len(train)} accounts, tested on {len(test)}\n")
            print(describe(model) + "\n")
            print(format_report(evaluate(config.labels(test), scores, config.labels(train), revenue)))
            print("\nWhat moves the scores most (average effect in points):")
            print(global_importance(model, test).to_string())
        else:
            model.fit(pd.read_csv(args.train))
            open_accounts = pd.read_csv(args.score)
            result = model.predict(open_accounts)
            result["top_drivers"] = top_drivers(model, open_accounts).to_numpy()
            sort_by = "revenue_at_risk" if "revenue_at_risk" in result.columns else "churn_likelihood"
            result.sort_values(sort_by, ascending=False).to_csv(args.out, index=False)
            print(describe(model))
            print(f"\nWrote scores for {len(result)} accounts to {args.out}")
    except (ValueError, FileNotFoundError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
