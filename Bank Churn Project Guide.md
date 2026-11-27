# Bank customer churn: what you’re building and how

A machine-learning system that gives every bank customer a churn probability before they leave, explains why, and lets a user play with “what if” changes. Dataset: European_Bank.csv, target column `Exited`.

## The project in one paragraph

Take \~10,000 customer records (credit score, geography, gender, age, tenure, balance, products, card, activity, salary). Train several classifiers to predict who will exit. Output a probability from 0 to 1 plus a yes/no flag at a chosen threshold. Then explain the drivers with feature importance, SHAP and partial dependence, and wrap everything in a Streamlit app. Finally, write it up.

Raw CSV*to*Clean + features*to*Stratified split*to*4 models*to*Evaluate*to*Explain*to*Streamlit*to*Paper + summary

### You must hand in three things

**Research paper**

EDA, insights, model comparison, recommendations.

**Streamlit dashboard**

Risk calculator, probability distribution, feature importance, what-if simulator.

**Executive summary**

One or two pages, no jargon, for non-technical decision makers.

**Note:** the PDF only describes the project. The data file European_Bank.csv is not inside it, so download it from your Unified Mentor portal first.

## Build steps, in order

1\. Preprocess

Check missing values and duplicates. Drop `CustomerId` and `Surname`. One-hot encode Geography and Gender. Scale numeric columns only for logistic regression; trees don’t need it.

2\. Engineer the four required features

| Feature | Suggested formula |
| --- | --- |
| Balance-to-salary ratio | Balance / (EstimatedSalary + 1) |
| Product density | NumOfProducts / (Tenure + 1) |
| Engagement-product interaction | IsActiveMember × NumOfProducts |
| Age-tenure interaction | Age × Tenure (optionally Tenure / Age) |

The PDF doesn’t fix the formulas, so state yours in the paper.

3\. Split

Stratified 80/20 split on `Exited` with a fixed seed. Add 5-fold stratified CV for model comparison; keep the test set untouched until the end.

4\. Train four models

Logistic Regression (baseline, readable coefficients), Decision Tree, Random Forest, Gradient Boosting. Add XGBoost since it’s optional but cheap. Tune lightly with RandomizedSearchCV.

5\. Evaluate

Report accuracy, precision, recall, F1 and ROC-AUC for every model in one table, plus confusion matrices. Then tune the decision threshold on validation data instead of defaulting to 0.5.

6\. Explain

Feature importance from the best tree model, SHAP summary and a few single-customer SHAP plots, and partial dependence for Age, NumOfProducts, Balance and IsActiveMember.

7\. Ship

Save the whole pipeline with joblib, build the Streamlit app around it, then write the paper and the executive summary from what the models actually showed.

## Starter code

Everything lives in a scikit-learn Pipeline so scaling and encoding are fit on training data only.

```
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_auc_score

df = pd.read_csv("European_Bank.csv").drop(columns=["CustomerId", "Surname"])
df["BalanceSalaryRatio"] = df.Balance / (df.EstimatedSalary + 1)
df["ProductDensity"]     = df.NumOfProducts / (df.Tenure + 1)
df["EngagementProduct"]  = df.IsActiveMember * df.NumOfProducts
df["AgeTenure"]          = df.Age * df.Tenure

X, y = df.drop(columns="Exited"), df["Exited"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

cat = ["Geography", "Gender"]
num = [c for c in X.columns if c not in cat]
pre = ColumnTransformer([
    ("cat", OneHotEncoder(drop="first"), cat),
    ("num", StandardScaler(), num)])

model = Pipeline([("pre", pre),
                  ("clf", GradientBoostingClassifier(random_state=42))])
model.fit(X_tr, y_tr)

proba = model.predict_proba(X_te)[:, 1]
print("ROC-AUC", roc_auc_score(y_te, proba))
print(classification_report(y_te, proba >= 0.35))   # tune this threshold
```

Folder layout I’d use

```
churn/
  data/European_Bank.csv
  notebooks/01_eda.ipynb  02_models.ipynb  03_explain.ipynb
  src/features.py  train.py
  models/churn_pipeline.joblib
  app.py            # Streamlit
  report/           # paper + executive summary
```

## Streamlit app: four modules

**Risk calculator**

Form with every input field. Shows probability, a risk band (low, medium, high) and the binary flag.

**Probability distribution**

Histogram of test-set probabilities with the current customer marked on it.

**Feature importance**

Bar chart of importances plus a saved SHAP summary image.

**What-if simulator**

Sliders for products, activity, balance, tenure. Show baseline vs. new probability and the change.

```
import streamlit as st, joblib, pandas as pd
model = joblib.load("models/churn_pipeline.joblib")

row = {"CreditScore": st.slider("Credit score", 300, 850, 650),
       "Geography": st.selectbox("Geography", ["France", "Spain", "Germany"]),
       # ... the other inputs
      }
X = pd.DataFrame([row])
# recompute the 4 engineered features here with the same function as training
p = model.predict_proba(X)[0, 1]
st.metric("Churn probability", f"{p:.1%}")
```

Put feature engineering in one shared function (or a transformer inside the Pipeline) so the app and training can never drift apart.

## Where projects like this go wrong

**Imbalance.** Churn is usually around 20% of rows, so a model that predicts “no churn” for everyone scores \~80% accuracy. Lead with recall, F1 and ROC-AUC, and tune the threshold.

**Distorted probabilities.** If you use class weights or resampling, predicted probabilities are no longer true probabilities. Since the project’s headline is a risk score, check a calibration curve and calibrate if needed.

**Leakage.** Fit scalers and encoders inside the Pipeline after the split, never on the full dataset.

**The brief’s conclusion may not match the data.** It says the study focuses on engagement and products rather than demographics, but Age and Geography often rank high in this kind of dataset. Report what your models show and say so plainly; don’t bend the story to the brief.

**Fairness.** Gender and Geography are inputs. Since the brief stresses regulatory compliance, compare performance across these groups and note it in the paper.

**Divide-by-zero.** Many balances are exactly 0 and salary can be tiny, so guard the ratio feature.

**Audience wording.** The PDF says “government stakeholders”; write the summary for non-technical bank or regulator readers: what was found, what to do, what it costs to be wrong.

## Progress checklist

0 of 12 done