"""Synthetic SaaS accounts, for running and testing the pipeline without customer data.

Each row is one account as it looked 90 days before its renewal date, plus what
then happened at renewal. The columns cover the data a SaaS company usually has,
grouped in DATA_DICTIONARY by the system it tends to come from.

Two hidden traits drive everything: how healthy the account is and how fast it
is growing. The observable columns are noisy readings of those traits, and the
outcome depends on the traits plus specific events (a champion leaving, late
payments, a competitor coming up on calls, hitting a plan limit).

Because the outcome is generated from rules written here, a model trained on
this data recovers those rules. Results on it say the pipeline works. They say
nothing about how well it will predict for a real customer base.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import LABELS

QUARTERS = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1", "2025Q2", "2025Q3", "2025Q4"]
PLANS = ["Starter", "Growth", "Enterprise"]
INDUSTRIES = ["Software", "Financial services", "Healthcare", "Retail", "Manufacturing", "Other"]
REGIONS = ["North America", "EMEA", "APAC"]

# column: (group, usual source system, meaning)
DATA_DICTIONARY = {
    "industry": ("Firmographics", "CRM", "Industry of the customer"),
    "region": ("Firmographics", "CRM", "Sales region"),
    "employee_count": ("Firmographics", "CRM or enrichment", "Size of the customer's company"),
    "plan": ("Contract and billing", "Billing", "Plan tier"),
    "arr": ("Contract and billing", "Billing", "Annual recurring revenue, in dollars"),
    "seats_purchased": ("Contract and billing", "Billing", "Licences on the contract"),
    "contract_term_months": ("Contract and billing", "CRM", "Length of the current contract"),
    "auto_renew": ("Contract and billing", "CRM", "1 if the contract renews automatically"),
    "discount_pct": ("Contract and billing", "CRM", "Discount off list price on the current contract"),
    "late_payments_12m": ("Contract and billing", "Billing", "Invoices paid late in the last 12 months"),
    "months_as_customer": ("Contract and billing", "CRM", "Tenure"),
    "prior_expansions": ("Contract and billing", "CRM", "Times the account has expanded before"),
    "seats_active": ("Adoption and usage", "Product analytics", "Licences used in the last 30 days"),
    "active_users_change_90d": ("Adoption and usage", "Product analytics", "Change in active users over 90 days, as a fraction"),
    "logins_per_user_30d": ("Adoption and usage", "Product analytics", "Average logins per active user in 30 days"),
    "days_since_last_login": ("Adoption and usage", "Product analytics", "Days since anyone at the account logged in"),
    "features_adopted": ("Adoption and usage", "Product analytics", "Key features in regular use, out of 10"),
    "integrations_connected": ("Adoption and usage", "Product analytics", "Integrations switched on"),
    "usage_vs_limit": ("Adoption and usage", "Product analytics", "Usage as a fraction of the plan's limit"),
    "admin_active_30d": ("Adoption and usage", "Product analytics", "1 if an administrator logged in during the last 30 days"),
    "onboarding_completed": ("Onboarding and training", "Customer success platform", "1 if onboarding was finished"),
    "days_to_first_value": ("Onboarding and training", "Customer success platform", "Days from signing to first real use"),
    "users_trained_pct": ("Onboarding and training", "Learning system", "Share of users who completed training"),
    "support_tickets_90d": ("Support", "Help desk", "Tickets opened in 90 days"),
    "p1_tickets_90d": ("Support", "Help desk", "Highest-severity tickets in 90 days"),
    "escalations_90d": ("Support", "Help desk", "Tickets escalated in 90 days"),
    "open_tickets": ("Support", "Help desk", "Tickets still open on the scoring date"),
    "avg_resolution_hours": ("Support", "Help desk", "Average time to resolve a ticket; empty if no tickets"),
    "csat_score": ("Surveys and feedback", "Help desk survey", "Average support satisfaction, 1 to 5; empty if no responses"),
    "nps": ("Surveys and feedback", "Survey tool", "Net promoter score, -100 to 100; empty if no responses"),
    "survey_response_rate": ("Surveys and feedback", "Survey tool", "Share of surveys answered in 12 months"),
    "feature_requests_open": ("Surveys and feedback", "Feedback tool", "Open feature requests from the account"),
    "csm_touches_90d": ("Relationship", "Customer success platform", "Meetings and calls with the success manager in 90 days"),
    "days_since_last_qbr": ("Relationship", "Customer success platform", "Days since the last business review; empty if never held"),
    "exec_sponsor": ("Relationship", "CRM", "1 if an executive sponsor is named"),
    "champion_left": ("Relationship", "CRM", "1 if the main champion left the customer in the last 6 months"),
    "webinar_attendance_12m": ("Relationship", "Marketing automation", "Webinars and events attended in 12 months"),
    "marketing_email_open_rate": ("Relationship", "Marketing automation", "Share of marketing emails opened"),
    "community_posts_90d": ("Relationship", "Community platform", "Posts in the user community in 90 days"),
    "competitor_mentions_90d": ("Conversation signals", "Call recording", "Calls in 90 days where a competitor came up"),
    "negative_sentiment_share": ("Conversation signals", "Call recording", "Share of calls and tickets with negative sentiment"),
}
COLUMNS = list(DATA_DICTIONARY)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def generate_accounts(n: int = 6000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    noise = lambda scale: rng.normal(0, scale, n)  # noqa: E731
    health = rng.normal(0, 1, n)
    growth = 0.3 * health + np.sqrt(1 - 0.3 ** 2) * rng.normal(0, 1, n)

    quarter = rng.integers(0, len(QUARTERS), n)
    plan = rng.choice(len(PLANS), n, p=[0.45, 0.38, 0.17])
    seats = np.maximum(3, np.round(np.exp(rng.normal([2.3, 3.6, 5.2], 0.6, (n, 3))[np.arange(n), plan]))).astype(int)
    discount = np.clip(np.round(rng.choice([0, 0, 10, 15, 20, 30], n) + noise(2)), 0, 40)
    arr = np.round(seats * np.array([180, 300, 420])[plan] * np.exp(noise(0.15)) * (1 - discount / 100), -1)
    term = rng.choice([12, 24, 36], n, p=[0.70, 0.20, 0.10])
    auto_renew = rng.binomial(1, 0.55, n)

    utilization = np.clip(0.66 + 0.14 * health + 0.05 * growth + noise(0.12), 0.05, 1.0)
    usage_vs_limit = np.clip(0.60 + 0.10 * health + 0.22 * growth + noise(0.15), 0.05, 1.4)
    onboarded = rng.binomial(1, _sigmoid(1.4 + 0.9 * health))
    tickets = rng.poisson(np.exp(0.9 - 0.25 * health + 0.15 * growth))
    p1_tickets = rng.binomial(tickets, _sigmoid(-2.0 - 0.8 * health))
    escalations = rng.binomial(tickets, _sigmoid(-2.3 - 0.7 * health))
    champion_left = rng.binomial(1, _sigmoid(-2.2 - 0.5 * health))
    late_payments = rng.poisson(np.exp(-1.2 - 0.5 * health))
    exec_sponsor = rng.binomial(1, _sigmoid(0.2 + 0.9 * health))
    competitor_mentions = rng.poisson(np.exp(-1.4 - 0.6 * health))
    negative_sentiment = np.clip(0.18 - 0.09 * health + noise(0.08), 0, 1)
    prior_expansions = rng.poisson(np.exp(-0.9 + 0.5 * growth))

    resolution = np.round(np.clip(np.exp(2.6 - 0.25 * health + noise(0.5)), 1, 400), 1)
    resolution[tickets == 0] = np.nan
    csat = np.round(np.clip(4.0 + 0.45 * health - 0.25 * (escalations > 0) + noise(0.5), 1, 5), 1)
    csat[(tickets == 0) | (rng.random(n) < 0.30)] = np.nan
    nps = np.clip(np.round(20 + 30 * health + noise(25)), -100, 100)
    nps[rng.random(n) < 0.25] = np.nan
    qbr = np.round(np.clip(rng.gamma(2.0, 45, n) - 20 * health, 5, 400))
    qbr[rng.random(n) < _sigmoid(-1.2 - 0.6 * health - 0.8 * (plan == 2))] = np.nan

    frame = pd.DataFrame({
        "account_id": [f"ACC-{i:05d}" for i in range(n)],
        "renewal_quarter": np.array(QUARTERS)[quarter],
        "industry": rng.choice(INDUSTRIES, n, p=[0.28, 0.16, 0.14, 0.14, 0.12, 0.16]),
        "region": rng.choice(REGIONS, n, p=[0.55, 0.30, 0.15]),
        "employee_count": np.round(seats * np.exp(rng.normal(1.6, 0.7, n))).astype(int),
        "plan": np.array(PLANS)[plan],
        "arr": arr,
        "seats_purchased": seats,
        "contract_term_months": term,
        "auto_renew": auto_renew,
        "discount_pct": discount,
        "late_payments_12m": late_payments,
        "months_as_customer": np.clip(np.round(rng.gamma(2.2, 11, n)), 3, 120).astype(int),
        "prior_expansions": prior_expansions,
        "seats_active": np.maximum(1, np.round(seats * utilization)).astype(int),
        "active_users_change_90d": np.round(np.clip(0.04 * health + 0.15 * growth + noise(0.12), -0.7, 0.9), 3),
        "logins_per_user_30d": np.round(np.clip(9 + 4 * health + noise(3), 0, None), 1),
        "days_since_last_login": np.clip(np.round(np.exp(0.9 - 0.9 * health + noise(0.7))), 0, 120).astype(int),
        "features_adopted": np.clip(np.round(5 + 1.8 * health + 0.8 * growth + noise(1.5)), 0, 10).astype(int),
        "integrations_connected": np.clip(np.round(2 + 0.9 * health + 0.5 * growth + noise(1)), 0, 6).astype(int),
        "usage_vs_limit": np.round(usage_vs_limit, 3),
        "admin_active_30d": rng.binomial(1, _sigmoid(1.6 + 1.0 * health)),
        "onboarding_completed": onboarded,
        "days_to_first_value": np.clip(np.round(np.exp(3.2 - 0.35 * health + noise(0.5))), 1, 365).astype(int),
        "users_trained_pct": np.round(np.clip(0.45 + 0.15 * health + 0.12 * onboarded + noise(0.18), 0, 1), 2),
        "support_tickets_90d": tickets,
        "p1_tickets_90d": p1_tickets,
        "escalations_90d": escalations,
        "open_tickets": rng.binomial(tickets, _sigmoid(-1.3 - 0.5 * health)),
        "avg_resolution_hours": resolution,
        "csat_score": csat,
        "nps": nps,
        "survey_response_rate": np.round(np.clip(0.30 + 0.08 * health + noise(0.15), 0, 1), 2),
        "feature_requests_open": rng.poisson(np.exp(0.2 + 0.25 * growth)),
        "csm_touches_90d": rng.poisson(np.exp(1.0 + 0.25 * (plan == 2) + 0.1 * health)),
        "days_since_last_qbr": qbr,
        "exec_sponsor": exec_sponsor,
        "champion_left": champion_left,
        "webinar_attendance_12m": rng.poisson(np.exp(0.1 + 0.35 * health + 0.2 * growth)),
        "marketing_email_open_rate": np.round(np.clip(0.28 + 0.06 * health + noise(0.10), 0, 1), 2),
        "community_posts_90d": rng.poisson(np.exp(-0.8 + 0.5 * health)),
        "competitor_mentions_90d": competitor_mentions,
        "negative_sentiment_share": np.round(negative_sentiment, 3),
    })

    # Outcome. Flat renewal is the reference class with a score of zero.
    churn = (-1.75 - 1.2 * health - 0.3 * growth
             + 1.2 * champion_left + 0.5 * np.minimum(late_payments, 3) + 0.6 * (p1_tickets > 0)
             + 0.6 * np.minimum(competitor_mentions, 2) + 2.0 * (negative_sentiment - 0.18)
             - 0.4 * exec_sponsor - 0.6 * auto_renew - 0.4 * (term > 12) - 0.5 * onboarded
             + 0.05 * quarter + noise(0.5))
    upsell = (-1.95 + 0.5 * health + 1.3 * growth
              + 3.0 * np.maximum(usage_vs_limit - 0.85, 0) + 0.7 * (utilization > 0.9)
              + 0.35 * np.minimum(prior_expansions, 2) - 0.8 * champion_left
              - 0.5 * np.minimum(competitor_mentions, 2) + noise(0.5))
    scores = np.column_stack([churn, np.zeros(n), upsell])
    probabilities = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    frame["outcome"] = np.array(LABELS)[(probabilities.cumsum(axis=1) > rng.random((n, 1))).argmax(axis=1)]
    return frame
