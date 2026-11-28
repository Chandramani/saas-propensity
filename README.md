# saas-propensity

Predicts what each SaaS account will do at renewal: **churn**, **flat renewal** or **upsell**, with a likelihood for each and the reasons behind the score.

It is built to be pointed at any customer's data. You give it a table of accounts and a short config naming a few columns. Data processing, feature extraction, feature selection and model selection are the same code for everyone and work out the rest from the data.

```
account table  ->  process  ->  extract features  ->  select features  ->  select model  ->  calibrate  ->  likelihoods + reasons
   (any columns)    infer each     encode, flag       drop constant,        cross-validate     so scores
                    column's type  missing, ratios    leaky, irrelevant,    candidates,        read as rates
                                                      redundant             simplest that wins
```

## Run it

Python 3.10 or later.

```
pip install -r requirements.txt
python -m propensity generate --out accounts.csv
python -m propensity evaluate --data accounts.csv --config examples/sample_config.json
```

`generate` writes 6,000 synthetic accounts. `evaluate` trains on the earlier renewal quarters, tests on the last two and prints each step:

```
Trained on 4472 accounts, tested on 1528

Data processing: 36 numeric, 5 binary, 3 categorical columns
Features: 59 extracted, 36 selected, 23 dropped
  20 dropped as no more informative than chance
  3 dropped as near-constant

Model selection (4 folds, lower log loss is better):
        model                        settings  log_loss  std_error  chosen
        prior                               -    0.9947     0.0072   False
     logistic                           C=0.1    0.6913     0.0159    True
     logistic                           C=1.0    0.6937     0.0163   False
     logistic                          C=10.0    0.6940     0.0163   False
random_forest              min_samples_leaf=5    0.7131     0.0108   False
random_forest             min_samples_leaf=20    0.7196     0.0095   False
          gbm learning_rate=0.03, max_depth=2    0.7055     0.0136   False
          gbm learning_rate=0.03, max_depth=3    0.7116     0.0134   False
          gbm  learning_rate=0.1, max_depth=2    0.7083     0.0131   False
          gbm  learning_rate=0.1, max_depth=3    0.7144     0.0134   False
Model used: logistic

Accounts tested: 1528
Log loss: 0.6809 (prior: 0.9858, 31% better)
Macro F1: 0.6391   Accuracy: 0.6996   Brier: 0.4184

outcome         share    AUC  precision  recall  lift, top 10%
churn           24.1%  0.886      0.749   0.486           3.47
flat_renewal    56.7%  0.766      0.693   0.867           1.53
upsell          19.2%  0.874      0.678   0.473           3.97

Calibration (predicted likelihood -> actual rate, accounts in five equal groups):
  churn         0.01 -> 0.00   0.05 -> 0.03   0.14 -> 0.16   0.30 -> 0.29   0.58 -> 0.72
  flat_renewal  0.34 -> 0.19   0.49 -> 0.44   0.59 -> 0.62   0.68 -> 0.75   0.77 -> 0.83
  upsell        0.01 -> 0.01   0.05 -> 0.03   0.14 -> 0.10   0.31 -> 0.24   0.55 -> 0.58

Churned revenue found in the top fifth by revenue at risk: 89%

What moves the scores most (average effect in points):
                          churn  flat_renewal  upsell  overall
usage_vs_limit              2.2           4.5     5.7      5.7
seat_utilization            1.2           2.3     2.9      2.9
active_users_change_90d     1.0           2.2     2.8      2.8
late_payments_12m           1.9           2.0     0.2      2.0
prior_expansions            0.4           1.7     2.0      2.0
exec_sponsor                1.9           1.7     0.3      1.9
p1_tickets_90d              1.9           1.4     0.5      1.9
negative_sentiment_share    1.8           1.4     1.1      1.8
days_since_last_login       1.0           1.7     0.7      1.7
competitor_mentions_90d     1.7           1.2     0.7      1.7
```

**Read these numbers as a test of the pipeline, not of predictive power.** The sample data is synthetic: outcomes are generated from rules in `propensity/data.py`, and the model recovers those rules. Logistic regression wins the model selection here largely because the outcomes were generated from a formula of the kind logistic regression fits. On real accounts the scores will be lower and the winning model may differ.

## Score open renewals

Train on accounts whose outcome is known, then score the ones coming up:

```
python -m propensity score --train history.csv --score open.csv --config my_config.json --out scores.csv
```

The output has one row per account, sorted by revenue at risk:

```
account_id  churn   flat  upsell predicted risk      arr  revenue_at_risk                                                                               top_drivers
 ACC-05093 0.7897 0.2100  0.0004     churn high 158510.0         125171.0               late_payments_12m (+5 pts); p1_tickets_90d (+5 pts); champion_left (+4 pts)
 ACC-03090 0.7701 0.2286  0.0013     churn high 155740.0         119932.0       p1_tickets_90d (+5 pts); days_since_last_login (+5 pts); late_payments_12m (+5 pts)
 ACC-00054 0.5037 0.4603  0.0360     churn high 146460.0          73772.0      champion_left (+24 pts); p1_tickets_90d (+17 pts); competitor_mentions_90d (+10 pts)
 ACC-01077 0.5581 0.4270  0.0149     churn high 129070.0          72028.0      competitor_mentions_90d (+8 pts); onboarding_completed (+7 pts); auto_renew (+6 pts)
 ACC-03851 0.5822 0.3805  0.0373     churn high 123060.0          71646.0 competitor_mentions_90d (+16 pts); p1_tickets_90d (+8 pts); onboarding_completed (+8 pts)
```

- The three likelihoods add up to 1.
- `predicted` is the most likely outcome. For ranking and for revenue forecasts, use the likelihoods, since the label throws away how sure the model is.
- `risk` is high at a churn likelihood of 0.40 or more, medium from 0.20.
- `revenue_at_risk` is recurring revenue times churn likelihood.
- `top_drivers` lists the features that most raised the likelihood of the predicted outcome for that account, in percentage points.

## Use it on your own data

One row per account, as the account looked on the scoring date (for example 90 days before renewal), plus the outcome for accounts that have already renewed. Then describe the table in a JSON config:

```json
{
  "id_column": "customer",
  "outcome_column": "status_at_renewal",
  "value_column": "mrr_usd",
  "time_column": "renewal_quarter",
  "label_map": {"Lost": "churn", "Renewed": "flat_renewal", "Expanded": "upsell"},
  "exclude": ["internal_owner"],
  "ratios": {"licence_use": ["licences_in_use", "licences"]}
}
```

| Setting | What it's for |
|---|---|
| `id_column` | Identifies the account. Never used as a feature. |
| `outcome_column`, `label_map` | The outcome and how your values map to the three labels |
| `value_column` | Recurring revenue. Used as a feature and to size revenue at risk. Optional. |
| `time_column` | Renewal period. Used to split and cross-validate by time. Never a feature. Optional. |
| `exclude` | Columns to ignore |
| `ratios` | Features to derive by dividing one column by another |
| `reference_date` | Date columns become "days before this". Defaults to the latest date in the training data. |

Every other column is handled automatically. If you only have revenue before and after renewal, `labels_from_revenue` in `propensity/config.py` derives the label.

`tests/test_model.py` has a test that runs the pipeline on a second customer whose export has different column names, numbers stored as text, yes/no flags, a date column, free-text notes, and two columns that give away the outcome. The same code handles it and drops both.

## What data to bring

The sample data covers what a SaaS company usually has. None of it is required: bring what you have, and columns you add are picked up without code changes.

| Group | Columns | Usual source |
|---|---|---|
| Firmographics | `industry`, `region`, `employee_count` | CRM, CRM or enrichment |
| Contract and billing | `plan`, `arr`, `seats_purchased`, `contract_term_months`, `auto_renew`, `discount_pct`, `late_payments_12m`, `months_as_customer`, `prior_expansions` | Billing, CRM |
| Adoption and usage | `seats_active`, `active_users_change_90d`, `logins_per_user_30d`, `days_since_last_login`, `features_adopted`, `integrations_connected`, `usage_vs_limit`, `admin_active_30d` | Product analytics |
| Onboarding and training | `onboarding_completed`, `days_to_first_value`, `users_trained_pct` | Customer success platform, Learning system |
| Support | `support_tickets_90d`, `p1_tickets_90d`, `escalations_90d`, `open_tickets`, `avg_resolution_hours` | Help desk |
| Surveys and feedback | `csat_score`, `nps`, `survey_response_rate`, `feature_requests_open` | Help desk survey, Survey tool, Feedback tool |
| Relationship | `csm_touches_90d`, `days_since_last_qbr`, `exec_sponsor`, `champion_left`, `webinar_attendance_12m`, `marketing_email_open_rate`, `community_posts_90d` | Customer success platform, CRM, Marketing automation, Community platform |
| Conversation signals | `competitor_mentions_90d`, `negative_sentiment_share` | Call recording |

`propensity/data.py` has a one-line meaning for every column.

## How each step works

### 1. Data processing and feature extraction (`features.py`)

Each column's type is inferred from its values on the training data, and the same treatment is then applied to any table that is scored.

| Kind | How it's recognised | What it becomes |
|---|---|---|
| Numeric | Numbers, or text that parses as numbers | Clipped to the 1st to 99th percentile. Log scale if heavily skewed. |
| Binary | Two values such as 0/1, yes/no, true/false | 0 or 1 |
| Date | Dates, or text that parses as dates | Days before the reference date |
| Categorical | Text with a limited number of distinct values | One column per common value. Values on under 1% of accounts are grouped as "other". |
| Dropped | Identifiers, free text, constants, empty columns | Nothing |

- **Missing values stay missing** and get a `<column>_missing` flag. An account that never answered a survey is telling you something, and a filled-in average would hide it.
- **Unseen values at scoring time** are handled: a new category counts as "other", and an out-of-range number is clipped to the training range.
- **A missing column at scoring time is an error**, not a silent zero.

### 2. Feature selection (`selection.py`)

Four filters in order. Every dropped feature is recorded with the reason.

| Filter | Drops a feature when | Why |
|---|---|---|
| Near-constant | One value covers 99.5% of accounts | Nothing to learn from |
| Suspected leakage | It separates one outcome from the rest almost perfectly by itself (AUC of 0.98 or more), or its name says it records the outcome | Real signals aren't that clean. Such a column was usually filled in after the outcome was known. |
| Relevance | Its mutual information with the outcome is no higher than the same feature scores against a shuffled outcome | It carries no more information than chance |
| Redundancy | It moves almost exactly with a more relevant feature (correlation of 0.95 or more) | Duplicates add noise and muddle the explanations |

### 3. Model selection (`model_selection.py`)

Candidates, from simplest to most flexible: the class-share prior, multinomial logistic regression, a random forest and gradient-boosted trees, each over a small grid of settings.

- **Folds follow time** when there is a time column: each fold trains on earlier renewal periods and validates on the next. Otherwise the folds are stratified by outcome.
- **Feature selection is refitted inside every fold**, on that fold's training part only, so the comparison isn't flattered by features chosen with sight of the validation data.
- **The metric is log loss**, because the output is a likelihood.
- **One-standard-error rule:** the winner is the simplest candidate within one standard error of the best. A more complex model has to be clearly better to be chosen.

Pass `--model logistic` or `--model gbm` to skip the comparison.

### 4. Calibration and scoring (`model.py`)

The chosen model is wrapped in probability calibration and refitted on all the training data. One multiclass model produces all three likelihoods, so they add up to 1.

### 5. Evaluation (`evaluate.py`)

The test set is the latest renewal periods. The report gives log loss against the prior, AUC, precision and recall per outcome, lift in the top tenth, a calibration table, and the share of churned revenue found in the top fifth of accounts by revenue at risk.

### 6. Explanations (`explain.py`)

For each feature, the account's value is replaced with the typical value and the account is scored again. The change in likelihood is that feature's contribution. It works for any model and any columns.

## Limits

- **Validated on synthetic data only.** Nothing here has been run on real customer accounts.
- **Needs history.** Training fails with fewer than 25 examples of any outcome, and a few hundred renewals is a more realistic minimum. A young company with few churned accounts won't get a usable model.
- **One row per account.** Trends have to arrive as columns, such as change in active users over 90 days. The pipeline doesn't build features from raw event logs.
- **Contraction counts as flat renewal.** A renewal at a lower amount isn't a separate label.
- **The leakage filter is a safeguard, not a guarantee.** It catches columns that give the outcome away by name or almost perfectly. A column that leaks partially can pass. Check that every column was known on the scoring date.
- **Relevance is measured one feature at a time**, so a feature that only matters in combination with another can be dropped. Use `--no-feature-selection` to compare.
- **Explanations are one feature at a time** too, and say what the model used, not what causes churn.
- **The model is retrained on each run** and not saved. Add persistence before scheduling it.

## Tests

```
python -m unittest discover -s tests
```
