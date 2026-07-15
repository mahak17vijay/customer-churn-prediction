"""
generate_data.py
Generates a synthetic SaaS product usage dataset for churn analysis.

This is SYNTHETIC data, built to realistically mimic patterns found in real
SaaS product usage (engagement, support tickets, plan type, satisfaction),
since real company data isn't available for a personal project. Relationships
between features and churn are intentionally built in (e.g. low engagement +
high support tickets -> higher churn probability) so the analysis has
genuine signal to find, not just noise.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 3000  # number of customers

# --- Base customer attributes ---
plan_type = np.random.choice(
    ["Basic", "Standard", "Premium"], size=N, p=[0.45, 0.35, 0.20]
)

tenure_months = np.random.gamma(shape=2.0, scale=8.0, size=N).clip(1, 60).astype(int)

# Monthly active days (0-30) -- engagement proxy
# Premium users tend to be a bit more engaged on average
base_engagement = np.random.beta(2, 2, size=N) * 30
plan_bonus = np.where(plan_type == "Premium", 3, np.where(plan_type == "Standard", 1, 0))
monthly_active_days = (base_engagement + plan_bonus).clip(0, 30).round(1)

# Feature usage count (distinct product features used per month)
feature_usage_count = np.random.poisson(lam=(monthly_active_days / 5 + 1)).clip(0, 20)

# Support tickets raised in the last 3 months
support_tickets = np.random.poisson(lam=1.2, size=N)
# Slight negative correlation: very low engagement users tend to raise more tickets (frustration)
support_tickets = np.where(monthly_active_days < 8, support_tickets + np.random.poisson(1.0, N), support_tickets)

# Customer satisfaction score (1-10), influenced by tickets and engagement
satisfaction_score = (
    7.5
    - 0.5 * support_tickets
    + 0.05 * monthly_active_days
    + np.random.normal(0, 1.0, N)
).clip(1, 10).round(1)

monthly_charge = np.where(
    plan_type == "Premium", np.random.normal(79, 8, N),
    np.where(plan_type == "Standard", np.random.normal(45, 5, N), np.random.normal(19, 3, N))
).clip(9, None).round(2)

# --- Churn probability model (ground truth signal) ---
# Higher churn risk for: low engagement, low satisfaction, high tickets, short tenure, Basic plan
z = (
    -0.22 * monthly_active_days
    - 0.55 * satisfaction_score
    + 0.45 * support_tickets
    - 0.03 * tenure_months
    + np.where(plan_type == "Basic", 1.0, np.where(plan_type == "Standard", 0.3, -0.7))
    + 2.6
)
churn_prob = 1 / (1 + np.exp(-z / 3))  # scaled logistic
churned = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "customer_id": [f"CUST{i:05d}" for i in range(1, N + 1)],
    "plan_type": plan_type,
    "tenure_months": tenure_months,
    "monthly_active_days": monthly_active_days,
    "feature_usage_count": feature_usage_count,
    "support_tickets_3mo": support_tickets,
    "satisfaction_score": satisfaction_score,
    "monthly_charge": monthly_charge,
    "churned": churned,
})

df.to_csv("saas_customer_data.csv", index=False)
print(f"Generated {len(df)} rows.")
print(f"Overall churn rate: {df['churned'].mean():.2%}")
print(df.head())
