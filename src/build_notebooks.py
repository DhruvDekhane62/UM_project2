"""Programmatically create and execute the three analysis Jupyter notebooks."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

from src.config import NOTEBOOKS_DIR, PROJECT_ROOT, ensure_directories


def _md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def _code(source: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(textwrap.dedent(source).strip())


def build_eda_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
            # 01 — Exploratory Data Analysis: European Bank Customer Churn

            This notebook audits `data/European_Bank.csv`, inspects distributions, churn rates across segments,
            evaluates the four engineered domain features, and summarizes evidence-based insights.
            """
        ),
        _code(
            """
            import json
            import sys
            from pathlib import Path
            import pandas as pd
            import numpy as np
            from IPython.display import Image, display

            PROJECT_ROOT = Path("..").resolve()
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from src.eda import load_dataset, run_eda
            from src.features import engineer_features

            df = load_dataset()
            print(f"Dataset shape: {df.shape}")
            df.head()
            """
        ),
        _code(
            """
            print("Missing values per column:\\n", df.isna().sum())
            print("\\nDuplicate rows:", df.duplicated().sum())
            print("Unique CustomerId count:", df["CustomerId"].nunique())
            print("Year unique values:", df["Year"].value_counts().to_dict())
            print("\\nData types:\\n", df.dtypes)
            """
        ),
        _code(
            """
            summary = run_eda()
            print(f"Overall churn rate: {summary['churn_rate']:.2%} ({summary['churn_counts']['1']} churned / {summary['n_rows']} total)")
            print("\\nChurn by Geography:")
            display(pd.DataFrame(summary["by_geography"]))
            print("\\nChurn by Gender:")
            display(pd.DataFrame(summary["by_gender"]))
            print("\\nChurn by Age Band:")
            display(pd.DataFrame(summary["by_age_band"]))
            print("\\nChurn by NumOfProducts:")
            display(pd.DataFrame(summary["by_num_products"]))
            print("\\nChurn by IsActiveMember:")
            display(pd.DataFrame(summary["by_active_member"]))
            """
        ),
        _code(
            """
            df_eng = engineer_features(df)
            df_eng["Exited"] = df["Exited"]
            display(df_eng.describe().T[["mean", "std", "min", "50%", "max"]].round(3))
            """
        ),
        _code(
            """
            for fig_name in [
                "eda_target_distribution.png",
                "eda_categorical_churn_rates.png",
                "eda_age_balance_distributions.png",
                "eda_correlation_heatmap.png",
                "eda_engineered_features.png",
            ]:
                print(fig_name)
                display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / fig_name)))
            """
        ),
        _md(
            """
            ## Evidence-Based EDA Insights

            1. **Clean but Imbalanced Dataset**: All 10,000 customer records have zero missing values and zero duplicates; `Year` is constant (`2025`) across all rows and is dropped alongside `CustomerId` and `Surname`. Exactly `20.37%` (`2,037`) exited, making accuracy alone misleading.
            2. **Age Is the Strongest Linear & Non-Linear Churn Signal**: Churn rises sharply from `7.56%` (ages 18–29) and `10.88%` (30–39) to `30.79%` (40–49) and peaks at **`56.04%`** (ages 50–59) before dropping to `27.95%` (60+). Mean age is `44.84` for churners vs `37.41` for retained customers (`r = +0.2853`).
            3. **Strong U-Shaped Product Effect**: Customers with `2` products have the lowest churn (`7.58%`), compared with `27.71%` for `1` product, **`82.71%`** for `3` products (`220/266`), and **`100.00%`** (`60/60`) for `4` products.
            4. **Germany Exhibits Double the Churn Rate**: German customers churn at **`32.44%`** (`814/2,509`) versus `16.15%` in France (`810/5,014`) and `16.67%` in Spain (`413/2,477`).
            5. **Active Engagement Nearly Halves Churn**: Inactive members (`IsActiveMember = 0`) churn at `26.85%` versus `14.27%` for active members (`IsActiveMember = 1`).
            6. **Gender Gap Exists in Base Churn Rate**: Female customers churn at `25.07%` (`1,139/4,543`) compared with `16.46%` for male customers (`898/5,457`).
            7. **Bimodal Balance Distribution**: `36.17%` of customers (`3,617`) carry a `€0` balance and churn at `13.82%`, while customers with positive balances churn at `24.08%` (mean balance `€91,108.54` among churned vs `€72,745.30` among retained).
            8. **Credit Card Ownership & Salary Show Weak Univariate Signal**: Credit card holders (`20.18%`) and non-holders (`20.81%`) churn at nearly identical rates, and `EstimatedSalary` (`r = 0.0121`) and `Tenure` (`r = -0.0140`) have near-zero linear correlation with churn.
            """
        ),
    ]
    return nb


def build_models_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
            # 02 — Predictive Modeling, Calibration & Threshold Optimization

            This notebook trains and evaluates five classifiers on a stratified 80/20 split (`random_state=42`)
            with 5-fold stratified CV, compares probability calibration, tunes the decision threshold on
            out-of-fold validation predictions, and evaluates the final pipeline on the untouched test set.
            """
        ),
        _code(
            """
            import json
            import sys
            from pathlib import Path
            import pandas as pd
            from IPython.display import Image, display

            PROJECT_ROOT = Path("..").resolve()
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from src.train import run_training

            metadata = run_training()
            comp_df = pd.read_csv(PROJECT_ROOT / "reports" / "metrics" / "model_comparison.csv")
            display(comp_df)
            """
        ),
        _code(
            """
            print("Best base model (selected by 5-fold CV ROC-AUC):", metadata["best_base_model"])
            print("Best hyperparameters:", json.dumps(metadata["best_params"][metadata["best_base_model"]], indent=2))
            print("\\nCalibration comparison (CV & Test Brier / ROC-AUC):")
            display(pd.DataFrame(metadata["calibration_comparison"]).T)
            print("Chosen calibration:", metadata["chosen_calibration"])
            print("Chosen threshold (validation F1-optimal):", metadata["chosen_threshold"])
            """
        ),
        _code(
            """
            print("Test metrics at default 0.50 threshold:", metadata["final_test_metrics_default_050"])
            print("Test metrics at tuned threshold:", metadata["final_test_metrics_tuned"])
            print("Confusion matrix (0.50):", metadata["final_confusion_matrix_050"])
            print("Confusion matrix (tuned):", metadata["final_confusion_matrix_tuned"])
            """
        ),
        _code(
            """
            for fig_name in [
                "model_comparison.png",
                "roc_pr_curves.png",
                "calibration_curve.png",
                "threshold_tuning.png",
                "confusion_matrices.png",
            ]:
                print(fig_name)
                display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / fig_name)))
            """
        ),
        _md(
            """
            ## Modeling Conclusions

            - **Model Selection**: Using strictly 5-fold stratified cross-validation on the `8,000` training records, **XGBoost** (`CV ROC-AUC = 0.8638`, `CV Brier = 0.1020`) and **Gradient Boosting** (`CV ROC-AUC = 0.8637`, `CV Brier = 0.1020`) substantially outperformed Logistic Regression (`CV ROC-AUC = 0.7625`) due to strong non-linear effects in `Age` and `NumOfProducts`.
            - **Calibration**: Uncalibrated XGBoost achieved the lowest CV Brier score (`0.10203`) compared with Platt scaling (`0.10335`) and Isotonic regression (`0.10243`), confirming that without artificial class resampling, log-loss probabilities remain well calibrated (`Test Brier = 0.0999`).
            - **Threshold Tuning**: Lowering the threshold from `0.50` to the validation-tuned **`0.32`** increased test Recall from `0.4816` (`196/407` churners caught) to **`0.6265`** (`255/407` churners caught) and boosted test F1 from `0.5994` to **`0.6235`**, trading precision (`0.7935` -> `0.6204`) to capture 59 additional at-risk customers.
            """
        ),
    ]
    return nb


def build_explain_notebook() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells = [
        _md(
            """
            # 03 — Explainability, Partial Dependence & Fairness Audit

            This notebook explains the final XGBoost churn pipeline using built-in gain importance,
            permutation importance, global and local SHAP plots, partial dependence plots (PDPs) for
            raw and engineered features, and a subgroup fairness check across `Gender` and `Geography`.
            """
        ),
        _code(
            """
            import sys
            from pathlib import Path
            import pandas as pd
            from IPython.display import Image, display

            PROJECT_ROOT = Path("..").resolve()
            if str(PROJECT_ROOT) not in sys.path:
                sys.path.insert(0, str(PROJECT_ROOT))

            from src.explain import run_explainability

            explain_summary = run_explainability()
            print("Top 10 Global SHAP Features:")
            display(pd.DataFrame(explain_summary["top_shap_features"]))
            print("\\nTest-Set Permutation Importance (ROC-AUC Drop):")
            display(pd.DataFrame(explain_summary["permutation_importance"]))
            print("\\nDemographic Fairness Audit:")
            display(pd.DataFrame(explain_summary["fairness_metrics"]))
            """
        ),
        _code(
            """
            for fig_name in [
                "feature_importance.png",
                "shap_summary.png",
                "shap_importance.png",
                "shap_customer_high.png",
                "shap_customer_borderline.png",
                "shap_customer_low.png",
                "pdp_raw_features.png",
                "pdp_engineered_features.png",
                "fairness_comparison.png",
            ]:
                print(fig_name)
                display(Image(filename=str(PROJECT_ROOT / "reports" / "figures" / fig_name)))
            """
        ),
        _md(
            """
            ## Explainability & Governance Takeaways

            - **Honest Assessment vs. Project Brief**: Although the brief emphasizes behavioral engagement over demographics, SHAP and permutation analyses show plainly that **both demographics (`Age`, `Geography_Germany`, `Gender_Male`) and product/engagement features (`NumOfProducts`, `IsActiveMember`) drive churn**. `Age` is the #1 SHAP contributor (`0.7980`), followed by `NumOfProducts` (`0.7044`), `IsActiveMember` (`0.2828`), `Gender_Male` (`0.2408`), and `Geography_Germany` (`0.2215`).
            - **Engineered Features Add Value**: `EngagementProduct` ranks #3 in XGBoost gain importance (`0.1337`) and #7 in SHAP (`0.1467`), while `BalanceSalaryRatio` (`0.1421`) captures wealth-to-income concentration.
            - **Subgroup Fairness**: Model discrimination (`ROC-AUC`) is highly consistent across `Gender` (`Female 0.8622`, `Male 0.8590`) and `Geography` (`France 0.8525`, `Germany 0.8633`, `Spain 0.8697`). Because base churn rates differ substantially (Germany `29.96%` vs France `17.14%` in test), applying a single global threshold (`0.32`) yields higher false-positive rates in Germany (`0.1813`) and among Female customers (`0.1191`), which retention governance should monitor.
            """
        ),
    ]
    return nb


def generate_and_execute_notebooks(execute: bool = True) -> list[Path]:
    ensure_directories()
    specs = [
        ("01_eda.ipynb", build_eda_notebook()),
        ("02_models.ipynb", build_models_notebook()),
        ("03_explain.ipynb", build_explain_notebook()),
    ]
    out_paths = []
    for filename, nb in specs:
        target = NOTEBOOKS_DIR / filename
        if execute:
            client = NotebookClient(
                nb,
                timeout=600,
                kernel_name="python3",
                resources={"metadata": {"path": str(NOTEBOOKS_DIR)}},
            )
            client.execute()
        with open(target, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        out_paths.append(target)
        print(f"Saved {'and executed ' if execute else ''}{target}")
    return out_paths


if __name__ == "__main__":
    generate_and_execute_notebooks(execute=True)
