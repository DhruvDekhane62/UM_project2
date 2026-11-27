"""Model explainability: Feature Importance, Permutation Importance, SHAP, PDPs, and Fairness."""

from __future__ import annotations

import json
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.inspection import PartialDependenceDisplay, permutation_importance
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    DATA_PATH,
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_DIR,
    MODELS_DIR,
    PIPELINE_PATH,
    RANDOM_STATE,
    RAW_DATA_FALLBACK,
    RAW_INPUT_COLUMNS,
    TARGET_COL,
    TEST_SIZE,
    ensure_directories,
)
from src.features import engineer_features

sns.set_theme(style="whitegrid", context="notebook")


def _load_split() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    path = DATA_PATH if DATA_PATH.exists() else RAW_DATA_FALLBACK
    df = pd.read_csv(path)
    X = df[RAW_INPUT_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).values
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def _compute_group_fairness(
    df_eval: pd.DataFrame,
    group_col: str,
    threshold: float,
) -> list[dict[str, Any]]:
    rows = []
    for grp_val, sub in df_eval.groupby(group_col):
        yt = sub[TARGET_COL].values
        yp = sub["predicted_proba"].values
        yhat = (yp >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yhat, labels=[0, 1]).ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        rows.append(
            {
                "attribute": group_col,
                "group": str(grp_val),
                "count": int(len(sub)),
                "actual_churn_rate": round(float(yt.mean()), 4),
                "mean_predicted_proba": round(float(yp.mean()), 4),
                "predicted_positive_rate": round(float(yhat.mean()), 4),
                "accuracy": round(float(accuracy_score(yt, yhat)), 4),
                "precision": round(float(precision_score(yt, yhat, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, yhat, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, yhat, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(yt, yp)), 4),
                "fpr": round(float(fpr), 4),
                "fnr": round(float(fnr), 4),
            }
        )
    return rows


def run_explainability() -> dict[str, Any]:
    ensure_directories()
    if not PIPELINE_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("Trained model artifacts not found. Run `python -m src.train` first.")

    final_pipeline = joblib.load(PIPELINE_PATH)
    best_base_pipeline = joblib.load(MODELS_DIR / "best_base_pipeline.joblib")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    chosen_threshold = float(metadata["chosen_threshold"])
    best_model_name = metadata["best_base_model"]

    X_train, X_test, y_train, y_test = _load_split()

    # 1. Feature names & built-in + permutation importances
    preprocessor = best_base_pipeline.named_steps["preprocessor"]
    classifier = best_base_pipeline.named_steps["classifier"]
    transformed_names = list(preprocessor.get_feature_names_out())

    if hasattr(classifier, "feature_importances_"):
        builtin_imp = np.asarray(classifier.feature_importances_, dtype=float)
    elif hasattr(classifier, "coef_"):
        builtin_imp = np.abs(np.asarray(classifier.coef_[0], dtype=float))
    else:
        builtin_imp = np.zeros(len(transformed_names), dtype=float)

    perm = permutation_importance(
        final_pipeline,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    # Note: permutation_importance runs on raw X_test (10 raw input cols)
    perm_df = (
        pd.DataFrame(
            {
                "raw_feature": RAW_INPUT_COLUMNS,
                "perm_importance_mean": perm.importances_mean,
                "perm_importance_std": perm.importances_std,
            }
        )
        .sort_values("perm_importance_mean", ascending=False)
        .reset_index(drop=True)
    )
    perm_df.to_csv(METRICS_DIR / "permutation_importance.csv", index=False)

    builtin_df = (
        pd.DataFrame(
            {
                "feature": transformed_names,
                "model_importance": builtin_imp,
            }
        )
        .sort_values("model_importance", ascending=False)
        .reset_index(drop=True)
    )
    builtin_df.to_csv(METRICS_DIR / "feature_importance.csv", index=False)

    # Plot combined Feature Importance (Model gain/Gini + Permutation AUC drop)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8), dpi=150)
    top_b = builtin_df.sort_values("model_importance", ascending=True)
    ax1.barh(top_b["feature"], top_b["model_importance"], color="#2A6F97", edgecolor="black", linewidth=0.5)
    ax1.set_title(f"{best_model_name} Built-in Feature Importance", fontweight="bold")
    ax1.set_xlabel("Relative Importance")

    top_p = perm_df.sort_values("perm_importance_mean", ascending=True)
    ax2.barh(
        top_p["raw_feature"],
        top_p["perm_importance_mean"],
        xerr=top_p["perm_importance_std"],
        color="#2B9348",
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
    )
    ax2.set_title("Permutation Importance on Test Set (ROC-AUC Drop)", fontweight="bold")
    ax2.set_xlabel("Mean ROC-AUC Decrease (± std)")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. SHAP Analysis on best_base_pipeline
    X_test_eng = engineer_features(X_test)
    X_test_trans = pd.DataFrame(preprocessor.transform(X_test_eng), columns=transformed_names, index=X_test.index)

    explainer = shap.TreeExplainer(classifier)
    shap_raw = explainer(X_test_trans)
    # Handle binary classification outputs where shap values may be 3D (n, p, 2)
    if shap_raw.values.ndim == 3:
        shap_exp = shap.Explanation(
            values=shap_raw.values[:, :, 1],
            base_values=shap_raw.base_values[:, 1] if np.ndim(shap_raw.base_values) > 1 else shap_raw.base_values,
            data=shap_raw.data,
            feature_names=transformed_names,
        )
    else:
        shap_exp = shap_raw

    mean_abs_shap = np.abs(shap_exp.values).mean(axis=0)
    shap_df = (
        pd.DataFrame({"feature": transformed_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df.to_csv(METRICS_DIR / "shap_importance.csv", index=False)

    # SHAP summary beeswarm
    plt.figure(figsize=(10, 6.5), dpi=150)
    shap.summary_plot(shap_exp.values, X_test_trans, show=False, max_display=15)
    plt.title(f"SHAP Summary Plot ({best_model_name}, Test Set)", fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # SHAP bar importance
    plt.figure(figsize=(9, 5.5), dpi=150)
    shap_sorted = shap_df.sort_values("mean_abs_shap", ascending=True)
    plt.barh(shap_sorted["feature"], shap_sorted["mean_abs_shap"], color="#D1495B", edgecolor="black", linewidth=0.5)
    plt.xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
    plt.title(f"Global Feature Impact via SHAP ({best_model_name})", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Single-customer SHAP waterfall plots (High risk, Borderline, Low risk)
    test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    high_idx = int(np.argmax(test_proba))
    low_idx = int(np.argmin(test_proba))
    border_idx = int(np.argmin(np.abs(test_proba - chosen_threshold)))

    customer_cases = [
        ("high", high_idx, "High-Risk Customer"),
        ("borderline", border_idx, "Borderline Customer (Near Threshold)"),
        ("low", low_idx, "Low-Risk Customer"),
    ]
    individual_cases_meta = []
    for tag, pos_idx, label in customer_cases:
        plt.figure(figsize=(9.5, 5.5), dpi=150)
        shap.plots.waterfall(shap_exp[pos_idx], max_display=12, show=False)
        plt.title(
            f"{label} | Pred Prob={test_proba[pos_idx]:.3f} | Actual Exited={int(y_test[pos_idx])}",
            fontweight="bold",
            fontsize=11,
        )
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"shap_customer_{tag}.png", dpi=150, bbox_inches="tight")
        plt.close()

        row_dict = X_test.iloc[pos_idx].to_dict()
        individual_cases_meta.append(
            {
                "case": tag,
                "predicted_proba": round(float(test_proba[pos_idx]), 4),
                "actual_exited": int(y_test[pos_idx]),
                "raw_features": {k: (float(v) if isinstance(v, (np.floating, float)) else int(v) if isinstance(v, (np.integer, int)) else str(v)) for k, v in row_dict.items()},
            }
        )

    # 3. Partial Dependence Plots (using sub-pipeline operating on engineered dataframe)
    eng_pipeline = Pipeline(
        steps=[
            ("preprocessor", best_base_pipeline.named_steps["preprocessor"]),
            ("classifier", best_base_pipeline.named_steps["classifier"]),
        ]
    )

    X_test_pdp = X_test_eng.copy()
    for col in X_test_pdp.select_dtypes(include=[np.number]).columns:
        X_test_pdp[col] = X_test_pdp[col].astype(float)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)
    PartialDependenceDisplay.from_estimator(
        eng_pipeline,
        X_test_pdp,
        features=["Age", "NumOfProducts", "Balance", "IsActiveMember"],
        categorical_features=["IsActiveMember"],
        ax=list(axes.flat),
        random_state=RANDOM_STATE,
    )
    fig.suptitle("Partial Dependence Plots: Key Raw Features", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pdp_raw_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)
    PartialDependenceDisplay.from_estimator(
        eng_pipeline,
        X_test_pdp,
        features=["BalanceSalaryRatio", "ProductDensity", "EngagementProduct", "AgeTenure"],
        ax=list(axes.flat),
        random_state=RANDOM_STATE,
    )
    fig.suptitle("Partial Dependence Plots: Engineered Features", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pdp_engineered_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Fairness check across Gender and Geography
    eval_df = X_test.copy()
    eval_df[TARGET_COL] = y_test
    eval_df["predicted_proba"] = test_proba

    fairness_rows = _compute_group_fairness(eval_df, "Gender", chosen_threshold) + _compute_group_fairness(
        eval_df, "Geography", chosen_threshold
    )
    fairness_df = pd.DataFrame(fairness_rows)
    fairness_df.to_csv(METRICS_DIR / "fairness_metrics.csv", index=False)

    fig, (ax_g, ax_geo) = plt.subplots(1, 2, figsize=(13, 5), dpi=150)
    gender_melt = fairness_df[fairness_df["attribute"] == "Gender"].melt(
        id_vars="group", value_vars=["precision", "recall", "f1", "roc_auc"], var_name="Metric", value_name="Score"
    )
    sns.barplot(data=gender_melt, x="group", y="Score", hue="Metric", palette="Set2", ax=ax_g)
    ax_g.set_ylim(0, 1.05)
    ax_g.set_title(f"Fairness Check by Gender (Threshold = {chosen_threshold:.2f})", fontweight="bold")
    ax_g.set_xlabel("")

    geo_melt = fairness_df[fairness_df["attribute"] == "Geography"].melt(
        id_vars="group", value_vars=["precision", "recall", "f1", "roc_auc"], var_name="Metric", value_name="Score"
    )
    sns.barplot(data=geo_melt, x="group", y="Score", hue="Metric", palette="Set2", ax=ax_geo)
    ax_geo.set_ylim(0, 1.05)
    ax_geo.set_title(f"Fairness Check by Geography (Threshold = {chosen_threshold:.2f})", fontweight="bold")
    ax_geo.set_xlabel("")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fairness_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "best_base_model": best_model_name,
        "chosen_threshold": chosen_threshold,
        "top_shap_features": shap_df.head(10).round(5).to_dict(orient="records"),
        "top_builtin_features": builtin_df.head(10).round(5).to_dict(orient="records"),
        "permutation_importance": perm_df.round(5).to_dict(orient="records"),
        "individual_shap_cases": individual_cases_meta,
        "fairness_metrics": fairness_rows,
    }
    with open(METRICS_DIR / "explainability_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    out = run_explainability()
    print(json.dumps(out, indent=2))
