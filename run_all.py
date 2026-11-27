"""End-to-end reproducibility runner for EDA, modeling, explainability, notebooks, and reports."""

from __future__ import annotations

import argparse
import shutil

from src.build_notebooks import generate_and_execute_notebooks
from src.config import DATA_PATH, RAW_DATA_FALLBACK, ensure_directories
from src.eda import run_eda
from src.explain import run_explainability
from src.generate_docs import generate_all_documents
from src.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Bank Customer Churn project end to end.")
    parser.add_argument(
        "--skip-notebooks",
        action="store_true",
        help="Skip executing Jupyter notebooks (still runs EDA, training, explainability, and docs).",
    )
    parser.add_argument(
        "--skip-docs",
        action="store_true",
        help="Skip DOCX/PDF report generation.",
    )
    args = parser.parse_args()

    ensure_directories()
    if not DATA_PATH.exists() and RAW_DATA_FALLBACK.exists():
        shutil.copy2(RAW_DATA_FALLBACK, DATA_PATH)

    print("[1/5] Running Exploratory Data Analysis...")
    eda_summary = run_eda()
    print(f"      Audited {eda_summary['n_rows']:,} rows | Churn rate: {eda_summary['churn_rate']:.2%}")

    print("[2/5] Training models, calibrating, and tuning threshold...")
    meta = run_training()
    print(
        f"      Selected {meta['best_base_model']} ({meta['chosen_calibration']}) | "
        f"Threshold: {meta['chosen_threshold']:.2f} | "
        f"Test ROC-AUC: {meta['final_test_metrics_tuned']['roc_auc']:.4f}"
    )

    print("[3/5] Generating SHAP, feature importance, PDPs, and fairness audit...")
    explain_summary = run_explainability()
    top3 = ", ".join(f["feature"] for f in explain_summary["top_shap_features"][:3])
    print(f"      Top 3 SHAP drivers: {top3}")

    if not args.skip_notebooks:
        print("[4/5] Building and executing Jupyter notebooks...")
        generate_and_execute_notebooks(execute=True)
    else:
        print("[4/5] Skipped notebook execution (--skip-notebooks).")

    if not args.skip_docs:
        print("[5/5] Generating Research Paper and Executive Summary (DOCX & PDF)...")
        docs = generate_all_documents()
        for k, v in docs.items():
            print(f"      {k}: {v}")
    else:
        print("[5/5] Skipped document generation (--skip-docs).")

    print("\nAll pipeline stages completed successfully.")


if __name__ == "__main__":
    main()
