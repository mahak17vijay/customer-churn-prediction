"""
churn_analysis.py
End-to-end churn analytics pipeline:
1. Exploratory Data Analysis (EDA)
2. Visualizations of key churn drivers
3. Predictive model (Logistic Regression + Random Forest) to predict churn
4. Model evaluation and feature importance
5. Saves all charts + a summary insights report
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

df = pd.read_csv("saas_customer_data.csv")

print("=" * 60)
print("BASIC DATASET INFO")
print("=" * 60)
print(df.shape)
print(df.dtypes)
print(df.isnull().sum())

# ------------------------------------------------------------------
# 1. EDA: Churn rate by segment
# ------------------------------------------------------------------
churn_by_plan = df.groupby("plan_type")["churned"].mean().sort_values(ascending=False)
print("\nChurn rate by plan type:\n", churn_by_plan)

overall_churn = df["churned"].mean()
print(f"\nOverall churn rate: {overall_churn:.2%}")

# ------------------------------------------------------------------
# 2. Visualizations
# ------------------------------------------------------------------

# Chart 1: Churn rate by plan type
fig, ax = plt.subplots(figsize=(6, 4))
churn_by_plan.plot(kind="bar", color=["#d62728", "#ff7f0e", "#2ca02c"], ax=ax)
ax.set_title("Churn Rate by Plan Type")
ax.set_ylabel("Churn Rate")
ax.set_xlabel("Plan Type")
for i, v in enumerate(churn_by_plan):
    ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("chart1_churn_by_plan.png")
plt.close()

# Chart 2: Engagement (monthly active days) vs churn
fig, ax = plt.subplots(figsize=(6, 4))
sns.boxplot(data=df, x="churned", y="monthly_active_days", ax=ax,
            hue="churned", palette={0: "#2ca02c", 1: "#d62728"}, legend=False)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Retained", "Churned"])
ax.set_title("Monthly Active Days: Retained vs Churned")
ax.set_xlabel("")
plt.tight_layout()
plt.savefig("chart2_engagement_vs_churn.png")
plt.close()

# Chart 3: Support tickets vs churn
fig, ax = plt.subplots(figsize=(6, 4))
ticket_churn = df.groupby("support_tickets_3mo")["churned"].mean()
ticket_churn = ticket_churn[ticket_churn.index <= 6]  # trim long tail for readability
ticket_churn.plot(kind="line", marker="o", color="#d62728", ax=ax)
ax.set_title("Churn Rate vs Support Tickets (last 3 months)")
ax.set_xlabel("Number of Support Tickets")
ax.set_ylabel("Churn Rate")
plt.tight_layout()
plt.savefig("chart3_tickets_vs_churn.png")
plt.close()

# Chart 4: Satisfaction score distribution
fig, ax = plt.subplots(figsize=(6, 4))
sns.kdeplot(data=df, x="satisfaction_score", hue="churned",
            common_norm=False, fill=True, alpha=0.4,
            palette={0: "#2ca02c", 1: "#d62728"}, ax=ax)
ax.set_title("Satisfaction Score Distribution: Retained vs Churned")
plt.tight_layout()
plt.savefig("chart4_satisfaction_distribution.png")
plt.close()

print("\nSaved 4 charts.")

# ------------------------------------------------------------------
# 3. Predictive model
# ------------------------------------------------------------------
feature_cols = ["plan_type", "tenure_months", "monthly_active_days",
                 "feature_usage_count", "support_tickets_3mo",
                 "satisfaction_score", "monthly_charge"]
X = df[feature_cols]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

categorical_cols = ["plan_type"]
numeric_cols = [c for c in feature_cols if c not in categorical_cols]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(drop="first"), categorical_cols),
    ("num", StandardScaler(), numeric_cols),
])

results = {}

# --- Logistic Regression ---
logreg_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, random_state=42, class_weight="balanced")),
])
logreg_pipeline.fit(X_train, y_train)
y_pred_lr = logreg_pipeline.predict(X_test)
y_proba_lr = logreg_pipeline.predict_proba(X_test)[:, 1]

results["Logistic Regression"] = {
    "accuracy": accuracy_score(y_test, y_pred_lr),
    "precision": precision_score(y_test, y_pred_lr),
    "recall": recall_score(y_test, y_pred_lr),
    "f1": f1_score(y_test, y_pred_lr),
    "roc_auc": roc_auc_score(y_test, y_proba_lr),
}

# 5-fold cross-validation (ROC-AUC) for robustness check
cv_scores_lr = cross_val_score(logreg_pipeline, X, y, cv=5, scoring="roc_auc")

# --- Random Forest ---
rf_pipeline = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, class_weight="balanced")),
])
rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)
y_proba_rf = rf_pipeline.predict_proba(X_test)[:, 1]

results["Random Forest"] = {
    "accuracy": accuracy_score(y_test, y_pred_rf),
    "precision": precision_score(y_test, y_pred_rf),
    "recall": recall_score(y_test, y_pred_rf),
    "f1": f1_score(y_test, y_pred_rf),
    "roc_auc": roc_auc_score(y_test, y_proba_rf),
}

cv_scores_rf = cross_val_score(rf_pipeline, X, y, cv=5, scoring="roc_auc")

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)
for name, metrics in results.items():
    print(f"\n{name}:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.3f}")

print(f"\nLogistic Regression 5-fold CV ROC-AUC: {cv_scores_lr.mean():.3f} (+/- {cv_scores_lr.std():.3f})")
print(f"Random Forest 5-fold CV ROC-AUC: {cv_scores_rf.mean():.3f} (+/- {cv_scores_rf.std():.3f})")

print("\nClassification report (Random Forest):")
print(classification_report(y_test, y_pred_rf, target_names=["Retained", "Churned"]))

# --- Confusion matrix chart ---
cm = confusion_matrix(y_test, y_pred_rf)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Retained", "Churned"],
            yticklabels=["Retained", "Churned"], ax=ax)
ax.set_title("Confusion Matrix - Random Forest")
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("chart5_confusion_matrix.png")
plt.close()

# --- Feature importance chart ---
ohe_cols = list(rf_pipeline.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(categorical_cols))
all_feature_names = ohe_cols + numeric_cols
importances = rf_pipeline.named_steps["clf"].feature_importances_
feat_imp = pd.Series(importances, index=all_feature_names).sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(6, 4))
feat_imp.plot(kind="barh", color="#1f77b4", ax=ax)
ax.set_title("Feature Importance - Random Forest")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("chart6_feature_importance.png")
plt.close()

print("\nFeature importances:\n", feat_imp.sort_values(ascending=False))
print("\nSaved confusion matrix + feature importance charts.")

# ------------------------------------------------------------------
# 4. Save a summary insights report (text)
# ------------------------------------------------------------------
top_driver = feat_imp.idxmax()

report = f"""CHURN ANALYTICS - INSIGHTS SUMMARY
===================================

Dataset: {len(df)} customers (synthetic SaaS product usage data)
Overall churn rate: {overall_churn:.1%}

KEY FINDINGS
------------
1. Churn rate by plan:
{churn_by_plan.to_string()}

2. Engagement is a strong churn signal: customers who churn show
   consistently lower monthly active days than retained customers.

3. Support ticket volume correlates with churn risk: customers
   raising more tickets in the last 3 months churn at a higher rate.

4. Top predictive feature (Random Forest): {top_driver}

MODEL PERFORMANCE
------------------
Logistic Regression - Accuracy: {results['Logistic Regression']['accuracy']:.1%}, ROC-AUC: {results['Logistic Regression']['roc_auc']:.3f}
Random Forest        - Accuracy: {results['Random Forest']['accuracy']:.1%}, ROC-AUC: {results['Random Forest']['roc_auc']:.3f}
Random Forest 5-fold CV ROC-AUC: {cv_scores_rf.mean():.3f} (+/- {cv_scores_rf.std():.3f})

RECOMMENDATIONS
----------------
- Prioritize proactive outreach for Basic-plan customers with low
  engagement and 2+ recent support tickets -- this segment shows the
  highest churn probability.
- Investigate root causes behind support tickets for low-engagement
  users; ticket volume is a leading indicator of churn risk.
- Consider an early-warning score (using the model's churn probability
  output) to flag at-risk accounts for the customer success team
  before they churn.
"""

with open("insights_report.txt", "w") as f:
    f.write(report)

print("\n" + report)
print("Saved insights_report.txt")
