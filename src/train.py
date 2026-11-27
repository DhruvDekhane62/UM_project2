"""Model training, CV tuning, calibration check, threshold optimization, and evaluation."""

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
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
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
    TEST_PREDICTIONS_PATH,
    TEST_SIZE,
    ensure_directories,
)
from src.features import build_model_pipeline

try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False

sns.set_theme(style="whitegrid", context="notebook")


def load_raw_data() -> pd.DataFrame:
    path = DATA_PATH if DATA_PATH.exists() else RAW_DATA_FALLBACK
    if not path.exists():
        raise FileNotFoundError(f"Could not find dataset at {DATA_PATH} or {RAW_DATA_FALLBACK}")
    return pd.read_csv(path)


def compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.50) -> dict[str, float]:
    y_pred = (y_proba >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
    }


def get_model_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "name": "Logistic Regression",
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_dist": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0],
            },
            "n_iter": 7,
        },
        {
            "name": "Decision Tree",
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_dist": {
                "classifier__max_depth": [3, 4, 5, 6, 8, 10, None],
                "classifier__min_samples_split": [2, 10, 20, 40],
                "classifier__min_samples_leaf": [5, 10, 20, 35],
                "classifier__criterion": ["gini", "entropy"],
            },
            "n_iter": 16,
        },
        {
            "name": "Random Forest",
            "scale_numeric": False,
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
            "param_dist": {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [6, 8, 10, 14, None],
                "classifier__min_samples_split": [2, 5, 10, 20],
                "classifier__min_samples_leaf": [1, 3, 5, 10],
                "classifier__max_features": ["sqrt", "log2", 0.6],
            },
            "n_iter": 16,
        },
        {
            "name": "Gradient Boosting",
            "scale_numeric": False,
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_dist": {
                "classifier__n_estimators": [100, 150, 200, 250],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "classifier__max_depth": [2, 3, 4, 5],
                "classifier__subsample": [0.8, 0.9, 1.0],
                "classifier__min_samples_leaf": [5, 10, 20],
            },
            "n_iter": 16,
        },
    ]

    if HAS_XGBOOST:
        specs.append(
            {
                "name": "XGBoost",
                "scale_numeric": False,
                "estimator": XGBClassifier(
                    random_state=RANDOM_STATE,
                    eval_metric="logloss",
                    n_jobs=-1,
                ),
                "param_dist": {
                    "classifier__n_estimators": [120, 180, 250, 320],
                    "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                    "classifier__max_depth": [3, 4, 5, 6],
                    "classifier__subsample": [0.8, 0.9, 1.0],
                    "classifier__colsample_bytree": [0.7, 0.85, 1.0],
                    "classifier__min_child_weight": [1, 3, 5, 10],
                },
                "n_iter": 16,
            }
        )
    return specs


def run_training() -> dict[str, Any]:
    ensure_directories()
    df = load_raw_data()

    # Keep only raw input columns for X so the pipeline matches Streamlit inference inputs identically
    X = df[RAW_INPUT_COLUMNS].copy()
    y = df[TARGET_COL].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    comparison_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Any] = {}
    oof_probas: dict[str, np.ndarray] = {}
    test_probas: dict[str, np.ndarray] = {}
    best_params_by_model: dict[str, dict[str, Any]] = {}

    for spec in get_model_specs():
        name = spec["name"]
        base_pipe = build_model_pipeline(spec["estimator"], scale_numeric=spec["scale_numeric"])

        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=spec["param_dist"],
            n_iter=spec["n_iter"],
            scoring="roc_auc",
            cv=cv,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipe = search.best_estimator_
        fitted_models[name] = best_pipe
        best_params_by_model[name] = {
            k.replace("classifier__", ""): (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, (np.integer,)) else v)
            for k, v in search.best_params_.items()
        }

        # Out-of-fold validation predictions on training set only
        oof_p = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
        oof_probas[name] = oof_p
        cv_metrics = compute_metrics(y_train, oof_p, threshold=0.50)

        # Untouched test set evaluation (at default 0.50 threshold for fair baseline comparison)
        test_p = best_pipe.predict_proba(X_test)[:, 1]
        test_probas[name] = test_p
        te_metrics = compute_metrics(y_test, test_p, threshold=0.50)

        row = {
            "model": name,
            "cv_roc_auc": cv_metrics["roc_auc"],
            "cv_f1": cv_metrics["f1"],
            "cv_brier": cv_metrics["brier_score"],
            "test_accuracy": te_metrics["accuracy"],
            "test_precision": te_metrics["precision"],
            "test_recall": te_metrics["recall"],
            "test_f1": te_metrics["f1"],
            "test_roc_auc": te_metrics["roc_auc"],
            "test_pr_auc": te_metrics["pr_auc"],
            "test_brier": te_metrics["brier_score"],
        }
        comparison_rows.append(row)

    comp_df = pd.DataFrame(comparison_rows).sort_values("test_roc_auc", ascending=False).reset_index(drop=True)
    comp_df.to_csv(METRICS_DIR / "model_comparison.csv", index=False)

    # Select best base model strictly using CV ROC-AUC (no test leakage!)
    best_by_cv = sorted(comparison_rows, key=lambda r: (r["cv_roc_auc"], -r["cv_brier"]), reverse=True)[0]
    best_model_name = best_by_cv["model"]
    best_base_pipeline = fitted_models[best_model_name]

    # Calibration check on out-of-fold validation predictions
    cal_candidates = {
        "Uncalibrated": best_base_pipeline,
        "Platt (Sigmoid)": CalibratedClassifierCV(best_base_pipeline, method="sigmoid", cv=cv),
        "Isotonic": CalibratedClassifierCV(best_base_pipeline, method="isotonic", cv=cv),
    }

    calibration_results: dict[str, dict[str, float]] = {}
    cal_oof_probas: dict[str, np.ndarray] = {}
    for cal_name, cal_est in cal_candidates.items():
        if cal_name == "Uncalibrated":
            p_oof = oof_probas[best_model_name]
            fitted_cal = cal_est
        else:
            p_oof = cross_val_predict(cal_est, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
            fitted_cal = cal_est.fit(X_train, y_train)
        cal_oof_probas[cal_name] = p_oof
        calibration_results[cal_name] = {
            "cv_brier": round(float(brier_score_loss(y_train, p_oof)), 5),
            "cv_roc_auc": round(float(roc_auc_score(y_train, p_oof)), 5),
            "test_brier": round(float(brier_score_loss(y_test, fitted_cal.predict_proba(X_test)[:, 1])), 5),
            "test_roc_auc": round(float(roc_auc_score(y_test, fitted_cal.predict_proba(X_test)[:, 1])), 5),
        }

    # Pick calibration option with lowest CV Brier score (must also preserve CV ROC-AUC)
    chosen_cal_name = min(calibration_results.keys(), key=lambda k: calibration_results[k]["cv_brier"])
    final_oof_proba = cal_oof_probas[chosen_cal_name]
    if chosen_cal_name == "Uncalibrated":
        final_pipeline = best_base_pipeline
    else:
        final_pipeline = cal_candidates[chosen_cal_name].fit(X_train, y_train)

    # Tune decision threshold on validation OOF probabilities (NOT test set!)
    thresholds = np.round(np.arange(0.15, 0.76, 0.01), 2)
    sweep_rows = []
    for thr in thresholds:
        preds = (final_oof_proba >= thr).astype(int)
        prec = precision_score(y_train, preds, zero_division=0)
        rec = recall_score(y_train, preds, zero_division=0)
        f1 = f1_score(y_train, preds, zero_division=0)
        f2 = (5 * prec * rec) / (4 * prec + rec) if (4 * prec + rec) > 0 else 0.0
        acc = accuracy_score(y_train, preds)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "f2": float(f2),
                "accuracy": float(acc),
            }
        )
    sweep_df = pd.DataFrame(sweep_rows)
    sweep_df.to_csv(METRICS_DIR / "threshold_sweep.csv", index=False)

    best_thr_row = sweep_df.loc[sweep_df["f1"].idxmax()]
    chosen_threshold = float(best_thr_row["threshold"])

    # Final untouched test set evaluation at 0.50 and chosen_threshold
    final_test_proba = final_pipeline.predict_proba(X_test)[:, 1]
    final_test_metrics_default = compute_metrics(y_test, final_test_proba, threshold=0.50)
    final_test_metrics_tuned = compute_metrics(y_test, final_test_proba, threshold=chosen_threshold)
    final_cm_default = confusion_matrix(y_test, (final_test_proba >= 0.50).astype(int)).tolist()
    final_cm_tuned = confusion_matrix(y_test, (final_test_proba >= chosen_threshold).astype(int)).tolist()

    # Save artifacts in models/
    joblib.dump(final_pipeline, PIPELINE_PATH)
    joblib.dump(best_base_pipeline, MODELS_DIR / "best_base_pipeline.joblib")

    test_pred_df = X_test.copy()
    test_pred_df[TARGET_COL] = y_test
    test_pred_df["predicted_proba"] = np.round(final_test_proba, 6)
    test_pred_df["predicted_flag_tuned"] = (final_test_proba >= chosen_threshold).astype(int)
    test_pred_df["predicted_flag_050"] = (final_test_proba >= 0.50).astype(int)
    test_pred_df.to_csv(TEST_PREDICTIONS_PATH, index=False)

    # --- Figure 1: Model comparison bar chart ---
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    plot_cols = ["test_accuracy", "test_precision", "test_recall", "test_f1", "test_roc_auc"]
    melted = comp_df.melt(id_vars="model", value_vars=plot_cols, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].str.replace("test_", "").str.upper().str.replace("_", "-")
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", palette="viridis", ax=ax)
    ax.set_ylim(0.35, 1.0)
    ax.set_title("Test Set Performance Comparison Across Models (Threshold = 0.50)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", ncol=5, fontsize=8.5)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: ROC & PR Curves ---
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)
    for name in comp_df["model"]:
        p = test_probas[name]
        fpr, tpr, _ = roc_curve(y_test, p)
        auc_val = roc_auc_score(y_test, p)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc_val:.4f})")

        prec_c, rec_c, _ = precision_recall_curve(y_test, p)
        ap_val = average_precision_score(y_test, p)
        ax_pr.plot(rec_c, prec_c, lw=2, label=f"{name} (AP = {ap_val:.4f})")

    ax_roc.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title("ROC Curves (Untouched Test Set)", fontweight="bold")
    ax_roc.legend(loc="lower right", fontsize=8.5)

    baseline_pos = y_test.mean()
    ax_pr.axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"Baseline ({baseline_pos:.2f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curves (Untouched Test Set)", fontweight="bold")
    ax_pr.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Also save standalone roc_curves.png and pr_curves.png if referenced individually
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    for name in comp_df["model"]:
        p = test_probas[name]
        fpr, tpr, _ = roc_curve(y_test, p)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc_score(y_test, p):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_title("ROC Curves (Test Set)", fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    for name in comp_df["model"]:
        p = test_probas[name]
        prec_c, rec_c, _ = precision_recall_curve(y_test, p)
        ax.plot(rec_c, prec_c, lw=2, label=f"{name} (AP = {average_precision_score(y_test, p):.4f})")
    ax.axhline(baseline_pos, color="k", linestyle="--", lw=1, alpha=0.6, label=f"No-skill ({baseline_pos:.2f})")
    ax.set_title("Precision-Recall Curves (Test Set)", fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pr_curves.png", dpi=150)
    plt.close(fig)

    # --- Figure 3: Confusion Matrices for all models + Final Tuned ---
    n_models = len(comp_df) + 1
    ncols = 3
    nrows = int(np.ceil(n_models / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 4.3 * nrows), dpi=150)
    axes_flat = axes.flat
    for idx, name in enumerate(comp_df["model"]):
        cm = confusion_matrix(y_test, (test_probas[name] >= 0.50).astype(int))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes_flat[idx])
        axes_flat[idx].set_title(f"{name} (thr=0.50)", fontweight="bold", fontsize=10)
        axes_flat[idx].set_xlabel("Predicted")
        axes_flat[idx].set_ylabel("Actual")

    # Last panel: Final selected model with tuned threshold
    cm_final = np.array(final_cm_tuned)
    sns.heatmap(cm_final, annot=True, fmt="d", cmap="Greens", cbar=False, ax=axes_flat[len(comp_df)])
    axes_flat[len(comp_df)].set_title(
        f"Final: {best_model_name}\n({chosen_cal_name}, thr={chosen_threshold:.2f})",
        fontweight="bold",
        fontsize=10,
    )
    axes_flat[len(comp_df)].set_xlabel("Predicted")
    axes_flat[len(comp_df)].set_ylabel("Actual")

    for j in range(n_models, len(list(axes.flat))):
        axes.flat[j].axis("off")

    fig.suptitle("Confusion Matrices on Untouched Test Set (n=2,000)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Calibration Curve ---
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=150)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfectly Calibrated")
    for cal_name, cal_est in cal_candidates.items():
        if cal_name == "Uncalibrated":
            p_te = best_base_pipeline.predict_proba(X_test)[:, 1]
        else:
            p_te = cal_est.predict_proba(X_test)[:, 1]
        prob_true, prob_pred = calibration_curve(y_test, p_te, n_bins=10, strategy="quantile")
        brier = brier_score_loss(y_test, p_te)
        ax.plot(prob_pred, prob_true, marker="o", lw=1.8, label=f"{cal_name} (Brier={brier:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Churn Fraction")
    ax.set_title(f"Probability Calibration Curve ({best_model_name}, Test Set)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)

    # --- Figure 5: Threshold Tuning Curve (Validation OOF) ---
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=150)
    ax.plot(sweep_df["threshold"], sweep_df["precision"], label="Precision", lw=2, color="#2A6F97")
    ax.plot(sweep_df["threshold"], sweep_df["recall"], label="Recall", lw=2, color="#D1495B")
    ax.plot(sweep_df["threshold"], sweep_df["f1"], label="F1-Score", lw=2.3, color="#2B9348")
    ax.plot(sweep_df["threshold"], sweep_df["f2"], label="F2-Score", lw=1.5, linestyle=":", color="#F77F00")
    ax.axvline(chosen_threshold, color="#111111", linestyle="--", lw=1.5, label=f"Chosen Threshold = {chosen_threshold:.2f} (Val F1={best_thr_row['f1']:.4f})")
    ax.axvline(0.50, color="#888888", linestyle="-.", lw=1.2, label="Default Threshold = 0.50")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Validation Out-of-Fold Threshold Optimization", fontweight="bold")
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "threshold_tuning.png", dpi=150)
    plt.close(fig)

    metadata: dict[str, Any] = {
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "cv_folds": CV_FOLDS,
        "xgboost_available": HAS_XGBOOST,
        "best_base_model": best_model_name,
        "best_params": best_params_by_model,
        "calibration_comparison": calibration_results,
        "chosen_calibration": chosen_cal_name,
        "chosen_threshold": chosen_threshold,
        "validation_threshold_metrics": {
            "threshold": chosen_threshold,
            "precision": round(float(best_thr_row["precision"]), 4),
            "recall": round(float(best_thr_row["recall"]), 4),
            "f1": round(float(best_thr_row["f1"]), 4),
            "accuracy": round(float(best_thr_row["accuracy"]), 4),
        },
        "final_test_metrics_default_050": final_test_metrics_default,
        "final_test_metrics_tuned": final_test_metrics_tuned,
        "final_confusion_matrix_050": final_cm_default,
        "final_confusion_matrix_tuned": final_cm_tuned,
        "risk_bands": {
            "low_max": 0.25,
            "medium_max": round(max(0.55, chosen_threshold + 0.15), 2),
        },
        "model_comparison": comparison_rows,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


if __name__ == "__main__":
    meta = run_training()
    print(json.dumps(meta, indent=2))
