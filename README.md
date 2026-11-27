# Predictive Modeling and Risk Scoring for Bank Customer Churn

End-to-end machine learning system for predicting retail bank customer churn (`Exited`), producing calibrated churn probabilities, explaining drivers via SHAP and partial dependence plots, auditing demographic fairness, and serving live interactive risk scoring + what-if retention simulations through Streamlit.

**Live Deployed Dashboard:** https://umproject2-rbxx5gju7gghetwrblmkqc.streamlit.app/

## Repository Structure

```text
├── data/
│   └── European_Bank.csv              # 10,000 customer records (target: Exited)
├── notebooks/
│   ├── 01_eda.ipynb                   # Executed EDA notebook & segment insights
│   ├── 02_models.ipynb                # Executed 5-model CV comparison, calibration & threshold tuning
│   └── 03_explain.ipynb               # Executed SHAP, permutation importance, PDPs & fairness audit
├── src/
│   ├── config.py                      # Central paths, feature schemas, constants, random seed (42)
│   ├── features.py                    # Shared feature engineering, input validation, sklearn Pipeline
│   ├── eda.py                         # EDA metrics & visualizations
│   ├── train.py                       # Stratified split, 5-fold CV tuning, calibration, threshold tuning
│   ├── explain.py                     # Feature importance, SHAP, PDPs, Gender/Geography fairness audit
│   ├── build_notebooks.py             # Programmatic notebook builder & nbclient executor
│   └── generate_docs.py               # Generates research_paper & executive_summary (DOCX + PDF)
├── models/
│   ├── churn_pipeline.joblib          # Final fitted end-to-end pipeline
│   ├── best_base_pipeline.joblib      # Best base tree pipeline for SHAP TreeExplainer
│   ├── model_metadata.json            # CV/test metrics, tuned threshold, risk tiers
│   └── test_predictions.csv           # Untouched test-set predictions for dashboard distribution
├── reports/
│   ├── figures/                       # Saved EDA, ROC/PR, calibration, SHAP, PDP & fairness charts
│   ├── metrics/                       # CSV/JSON summaries of EDA, model benchmark, SHAP & fairness
│   ├── research_paper.docx / .pdf     # Full academic/technical paper with embedded figures & tables
│   └── executive_summary.docx / .pdf  # Concise 1-page non-technical stakeholder brief
├── app.py                             # 4-module Streamlit dashboard
├── run_all.py                         # Single-command end-to-end reproduction runner
├── requirements.txt                   # Core Python dependencies
└── README.md
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Reproduce Training, Explainability, Notebooks & Reports

```powershell
python run_all.py
```

Optional flags:
- `python run_all.py --skip-notebooks` (skip re-executing `.ipynb` files)
- `python run_all.py --skip-docs` (skip DOCX/PDF export)

## Run the Streamlit Dashboard

- **Live App:** https://umproject2-rbxx5gju7gghetwrblmkqc.streamlit.app/
- **Run Locally:**

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Dashboard Modules
1. **Churn Risk Calculator**: Inputs for all 10 raw customer attributes, live churn probability (`0–100%`), risk band (`Low <25%`, `Medium 25–55%`, `High >=55%`), binary exit flag (`threshold = 0.32`), and real-time engineered feature values.
2. **Probability Distribution**: Interactive histogram of untouched test-set probabilities (`n = 2,000`) highlighting the decision threshold, current customer percentile, and observed churn rates per risk tier.
3. **Feature Importance & Explainability**: Global Mean `|SHAP|`, model gain importance, permutation ROC-AUC drop, partial dependence plots, and Gender/Geography fairness metrics.
4. **What-If Scenario Simulator**: Interactive sliders for `NumOfProducts`, `IsActiveMember`, `Balance`, `Tenure`, `HasCrCard`, and `EstimatedSalary` showing baseline vs. simulated churn probability and percentage-point delta.

## Results Summary (Untouched Test Set, n = 2,000)

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7625 | 0.8090 | 0.6068 | 0.1744 | 0.2710 | 0.7745 | 0.1348 |
| Decision Tree | 0.8367 | 0.8620 | 0.7911 | 0.4373 | 0.5633 | 0.8461 | 0.1064 |
| Random Forest | 0.8569 | 0.8640 | 0.7848 | 0.4570 | 0.5776 | 0.8587 | 0.1021 |
| Gradient Boosting | 0.8637 | 0.8720 | 0.7984 | 0.4963 | 0.6121 | 0.8697 | 0.0983 |
| **XGBoost (thr=0.50)** | **0.8638** | 0.8690 | 0.7935 | 0.4816 | 0.5994 | 0.8647 | 0.0999 |
| **XGBoost (tuned thr=0.32)** | **0.8638** | **0.8460** | **0.6204** | **0.6265** | **0.6235** | **0.8647** | **0.0999** |

### Top 5 Churn Drivers (Global Mean |SHAP| on XGBoost)
1. **Age** (`0.7980`) — churn surges from `7.56%` (ages 18–29) to `56.04%` (ages 50–59).
2. **NumOfProducts** (`0.7044`) — U-shaped pattern: 2 products is lowest (`7.58%`), 1 product (`27.71%`), 3 products (`82.71%`), 4 products (`100.00%`).
3. **IsActiveMember** (`0.2828`) — inactive members churn at `26.85%` vs `14.27%` for active members.
4. **Gender_Male** (`0.2408`) — female customers churn at `25.07%` vs `16.46%` for male customers.
5. **Geography_Germany** (`0.2215`) — Germany churn (`32.44%`) is roughly double France (`16.15%`) and Spain (`16.67%`).

## Key Visual Outputs

- `reports/figures/eda_categorical_churn_rates.png`
- `reports/figures/roc_pr_curves.png`
- `reports/figures/calibration_curve.png`
- `reports/figures/threshold_tuning.png`
- `reports/figures/shap_summary.png`
- `reports/figures/pdp_raw_features.png`
- `reports/figures/fairness_comparison.png`
