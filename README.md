# Customer Churn Analytics & Prediction

End-to-end churn analytics pipeline for a synthetic SaaS product-usage dataset — from exploratory analysis to a validated predictive model and business-facing recommendations.

## What it does

1. **Generates data** (`generate_data.py`) — synthetic SaaS customer dataset (3,000 customers) with realistic relationships between engagement, support tickets, plan type, and churn
2. **Analyzes churn drivers** (`churn_analysis.py`) — EDA on churn rate by plan, engagement, support tickets, and satisfaction
3. **Builds predictive models** — Logistic Regression and Random Forest, using class-weighted training to handle class imbalance
4. **Evaluates models** — precision, recall, F1, ROC-AUC, and 5-fold cross-validation
5. **Generates a business insights report** (`insights_report.txt`) with concrete retention recommendations

## Key results

- Recall improved from under 10% to 48–60% after addressing class imbalance with `class_weight="balanced"` — a plain-accuracy model looked fine on paper but was barely catching actual churners
- ROC-AUC ~0.68–0.70, validated via 5-fold cross-validation
- Top churn drivers identified: engagement (monthly active days), support ticket volume, and plan type

## Files

| File | Description |
|---|---|
| `generate_data.py` | Generates the synthetic dataset |
| `churn_analysis.py` | Full pipeline: EDA, visualizations, modeling, evaluation |
| `churn_analysis_notebook.ipynb` | Same analysis in notebook form with narrative |
| `saas_customer_data.csv` | The dataset used |
| `chart1`–`chart6` | Visualizations (churn by plan, engagement, tickets, satisfaction, confusion matrix, feature importance) |
| `insights_report.txt` | Business-facing summary with recommendations |

## Running it

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python generate_data.py
python churn_analysis.py
```

**Note:** This uses a synthetic dataset (no real company data), built with intentional signal between features and churn so the analysis has genuine patterns to find.
