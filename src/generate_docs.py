"""Generate Research Paper (DOCX + PDF) and Executive Summary (DOCX + PDF) from verified outputs."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from src.config import FIGURES_DIR, METADATA_PATH, METRICS_DIR, REPORTS_DIR, ensure_directories

NAVY = RGBColor(20, 54, 93)
SLATE = RGBColor(60, 72, 88)
DARK = RGBColor(33, 37, 41)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _configure_styles(doc: Document, compact: bool = False) -> None:
    for section in doc.sections:
        margin = 0.52 if compact else 0.85
        section.top_margin = Inches(margin)
        section.bottom_margin = Inches(margin)
        section.left_margin = Inches(0.60 if compact else margin)
        section.right_margin = Inches(0.60 if compact else margin)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(9.5 if compact else 10.5)
    normal.font.color.rgb = DARK
    normal.paragraph_format.space_after = Pt(2.5 if compact else 6)
    normal.paragraph_format.line_spacing = 1.07 if compact else 1.15


def _add_heading(doc: Document, text: str, level: int = 1, compact: bool = False) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt((7 if compact else 12) if level == 1 else (5 if compact else 8))
    p.paragraph_format.space_after = Pt(3 if compact else 4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Calibri"
    if level == 1:
        run.font.size = Pt(12.5 if compact else 14)
        run.font.color.rgb = NAVY
    elif level == 2:
        run.font.size = Pt(11 if compact else 12)
        run.font.color.rgb = SLATE
    else:
        run.font.size = Pt(10.5 if compact else 11)
        run.font.color.rgb = DARK


def _add_bullet(doc: Document, lead: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    r_lead = p.add_run(lead)
    r_lead.bold = True
    p.add_run(text)


def _add_rich_paragraph(doc: Document, text: str) -> None:
    """Render inline **bold** and `code` markers cleanly into Word runs."""
    import re

    p = doc.add_paragraph()
    tokens = re.split(r"(\*\*.*?\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            run = p.add_run(tok[2:-2])
            run.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            run = p.add_run(tok[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(9.5)
        else:
            p.add_run(tok)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]], font_pt: float = 9.0) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for idx, h in enumerate(headers):
        hdr_cells[idx].text = ""
        run = hdr_cells[idx].paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(font_pt)
        run.font.color.rgb = RGBColor(255, 255, 255)
        _set_cell_shading(hdr_cells[idx], "14365D")

    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F4F7FA" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cells[c_idx].text = ""
            run = cells[c_idx].paragraphs[0].add_run(str(val))
            run.font.size = Pt(font_pt)
            _set_cell_shading(cells[c_idx], bg)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, img_path: Path, caption: str, width_inches: float = 6.2) -> None:
    if not img_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(img_path), width=Inches(width_inches))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(6)
    run = cap.add_run(caption)
    run.italic = True
    run.font.size = Pt(9)
    run.font.color.rgb = SLATE


def _export_docx_to_pdf_via_word(docx_path: Path, pdf_path: Path) -> bool:
    """Convert DOCX to PDF using Microsoft Word COM automation when available."""
    ps_script = f"""
    $word = New-Object -ComObject Word.Application
    $word.Visible = $false
    $word.DisplayAlerts = 0
    try {{
        $doc = $word.Documents.Open('{str(docx_path.resolve())}')
        $doc.SaveAs([ref] '{str(pdf_path.resolve())}', [ref] 17)
        $doc.Close($false)
    }} finally {{
        $word.Quit()
        [System.Runtime.Interopservices.Marshal]::ReleaseComObject($word) | Out-Null
    }}
    """
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    return proc.returncode == 0 and pdf_path.exists()


def _load_all_artifacts() -> dict[str, Any]:
    with open(METRICS_DIR / "eda_summary.json", "r", encoding="utf-8") as f:
        eda = json.load(f)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(METRICS_DIR / "explainability_summary.json", "r", encoding="utf-8") as f:
        explain = json.load(f)
    comp_df = pd.read_csv(METRICS_DIR / "model_comparison.csv")
    fairness_df = pd.read_csv(METRICS_DIR / "fairness_metrics.csv")
    return {
        "eda": eda,
        "meta": meta,
        "explain": explain,
        "comp_df": comp_df,
        "fairness_df": fairness_df,
    }


def build_research_paper(artifacts: dict[str, Any]) -> tuple[Path, Path]:
    eda = artifacts["eda"]
    meta = artifacts["meta"]
    explain = artifacts["explain"]
    comp_df: pd.DataFrame = artifacts["comp_df"]
    fairness_df: pd.DataFrame = artifacts["fairness_df"]

    best_model = meta["best_base_model"]
    thr = meta["chosen_threshold"]
    m_def = meta["final_test_metrics_default_050"]
    m_tun = meta["final_test_metrics_tuned"]
    cm_def = meta["final_confusion_matrix_050"]
    cm_tun = meta["final_confusion_matrix_tuned"]
    cal = meta["calibration_comparison"][meta["chosen_calibration"]]
    top_shap = explain["top_shap_features"][:5]

    geo_map = {r["Geography"]: r for r in eda["by_geography"]}
    gen_map = {r["Gender"]: r for r in eda["by_gender"]}
    age_map = {r["AgeBand"]: r for r in eda["by_age_band"]}
    prod_map = {r["NumOfProducts"]: r for r in eda["by_num_products"]}
    act_map = {r["IsActiveMember"]: r for r in eda["by_active_member"]}

    doc = Document()
    _configure_styles(doc, compact=False)

    # Title Block
    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_after = Pt(4)
    r_title = title_p.add_run("Predictive Modeling and Risk Scoring for Bank Customer Churn:\nAn Explainable Machine Learning Study")
    r_title.bold = True
    r_title.font.size = Pt(18)
    r_title.font.color.rgb = NAVY

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_after = Pt(12)
    r_sub = sub_p.add_run(
        f"Dataset: European_Bank.csv (n = {eda['n_rows']:,}, Snapshot Year {eda['year_value']}) | "
        f"Selected Model: {best_model} | Decision Threshold: {thr:.2f}"
    )
    r_sub.italic = True
    r_sub.font.size = Pt(10)
    r_sub.font.color.rgb = SLATE

    # Abstract
    _add_heading(doc, "Abstract", level=1)
    _add_rich_paragraph(doc, 
        f"Retail banks face substantial revenue erosion and elevated acquisition costs when customers exit silently. "
        f"This study develops an end-to-end, explainable churn risk scoring system on {eda['n_rows']:,} customer records "
        f"from European_Bank.csv (churn rate {eda['churn_rate']*100:.2f}%, {eda['churn_counts']['1']:,} churned customers). "
        f"Four domain-engineered features—BalanceSalaryRatio, ProductDensity, EngagementProduct, and AgeTenure—were "
        f"embedded directly inside a leakage-free scikit-learn Pipeline alongside one-hot encoding and model-appropriate "
        f"scaling. Five classifiers (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and XGBoost) "
        f"were tuned via 5-fold stratified cross-validation on an 80% training split ({meta['train_rows']:,} rows). "
        f"{best_model} achieved the highest 5-fold CV ROC-AUC ({cal['cv_roc_auc']:.4f}) and lowest CV Brier score "
        f"({cal['cv_brier']:.5f}), confirming well-calibrated probabilities without class resampling distortion. "
        f"Optimizing the decision threshold on out-of-fold validation probabilities yielded a threshold of {thr:.2f} "
        f"(validation F1 = {meta['validation_threshold_metrics']['f1']:.4f}). On the untouched test set ({meta['test_rows']:,} rows), "
        f"the final pipeline achieved ROC-AUC = {m_tun['roc_auc']:.4f}, PR-AUC = {m_tun['pr_auc']:.4f}, and Brier score = {m_tun['brier_score']:.4f}, "
        f"while shifting the threshold from 0.50 to {thr:.2f} raised recall from {m_def['recall']*100:.2f}% to {m_tun['recall']*100:.2f}% "
        f"({cm_tun[1][1]} vs {cm_def[1][1]} churners detected). Global SHAP and permutation analyses identify "
        f"{', '.join(f['feature'] for f in top_shap)} as the dominant churn drivers."
    )

    # 1. Introduction
    _add_heading(doc, "1. Introduction and Business Context", level=1)
    _add_rich_paragraph(doc, 
        "Customer retention directly governs Customer Lifetime Value (CLV), deposit stability, cross-sell economics, "
        "and long-term retail banking competitiveness. Traditional churn reporting is retrospective—analyzing closed accounts "
        "after revenue has already departed. Modern retention strategy requires forward-looking probability scoring that flags "
        "at-risk customers before exit, ranks intervention priority, and explains individual risk factors so relationship "
        "managers and regulators can trust and audit automated decisions."
    )
    _add_rich_paragraph(doc, 
        "Accordingly, this project delivers: (1) a leakage-free predictive pipeline producing calibrated churn probabilities "
        "(0–1) and an optimized binary alert flag; (2) global and local model explainability using SHAP, feature importance, "
        "and partial dependence plots; (3) a subgroup fairness audit across Gender and Geography; and (4) an interactive "
        "four-module Streamlit web application supporting real-time risk scoring and what-if retention simulation."
    )

    # 2. Data & EDA
    _add_heading(doc, "2. Dataset Audit and Exploratory Data Analysis", level=1)
    _add_rich_paragraph(doc, 
        f"European_Bank.csv contains {eda['n_rows']:,} unique customer records across {eda['n_cols']} columns with "
        f"{eda['total_missing']} missing values and {eda['duplicate_rows']} duplicate rows. Inspection revealed that the "
        f"`Year` column is constant ({eda['year_value']}) across all {eda['n_rows']:,} rows; because it carries zero variance, "
        f"it was dropped alongside the non-predictive identifiers `CustomerId` and `Surname`. The target variable `Exited` "
        f"is moderately imbalanced, with {eda['churn_counts']['0']:,} retained customers ({(1-eda['churn_rate'])*100:.2f}%) and "
        f"{eda['churn_counts']['1']:,} churned customers ({eda['churn_rate']*100:.2f}%)."
    )

    eda_rows = [
        ["Geography", f"France: {geo_map['France']['churn_rate']*100:.2f}% (n={geo_map['France']['count']:,}); Spain: {geo_map['Spain']['churn_rate']*100:.2f}% (n={geo_map['Spain']['count']:,})", f"Germany: {geo_map['Germany']['churn_rate']*100:.2f}% (n={geo_map['Germany']['count']:,})"],
        ["Gender", f"Male: {gen_map['Male']['churn_rate']*100:.2f}% (n={gen_map['Male']['count']:,})", f"Female: {gen_map['Female']['churn_rate']*100:.2f}% (n={gen_map['Female']['count']:,})"],
        ["Age Band", f"18–29: {age_map['18-29']['churn_rate']*100:.2f}%; 30–39: {age_map['30-39']['churn_rate']*100:.2f}%", f"40–49: {age_map['40-49']['churn_rate']*100:.2f}%; 50–59: {age_map['50-59']['churn_rate']*100:.2f}%; 60+: {age_map['60+']['churn_rate']*100:.2f}%"],
        ["NumOfProducts", f"2 products: {prod_map['2.0']['churn_rate']*100:.2f}% (n={prod_map['2.0']['count']:,}); 1 product: {prod_map['1.0']['churn_rate']*100:.2f}%", f"3 products: {prod_map['3.0']['churn_rate']*100:.2f}% (n={prod_map['3.0']['count']:,}); 4 products: {prod_map['4.0']['churn_rate']*100:.2f}% (n={prod_map['4.0']['count']:,})"],
        ["IsActiveMember", f"Active (1): {act_map['1.0']['churn_rate']*100:.2f}% (n={act_map['1.0']['count']:,})", f"Inactive (0): {act_map['0.0']['churn_rate']*100:.2f}% (n={act_map['0.0']['count']:,})"],
        ["Account Balance", f"Zero balance (€0): {eda['zero_balance']['zero_balance_churn_rate']*100:.2f}% (n={eda['zero_balance']['zero_balance_count']:,})", f"Positive balance: {eda['zero_balance']['positive_balance_churn_rate']*100:.2f}% (Churned mean €{eda['mean_balance_churned']:,.2f})"],
    ]
    _add_table(doc, ["Dimension", "Lower-Risk Segment(s)", "Higher-Risk Segment(s)"], eda_rows, font_pt=8.5)

    _add_bullet(doc, "Severe non-linear product cliff: ", f"Two-product customers exhibit the lowest churn ({prod_map['2.0']['churn_rate']*100:.2f}%), whereas three-product ({prod_map['3.0']['churn_rate']*100:.2f}%) and four-product ({prod_map['4.0']['churn_rate']*100:.2f}%) customers exit overwhelmingly.")
    _add_bullet(doc, "Mid-life churn concentration: ", f"Mean age of churned customers is {eda['mean_age_churned']:.2f} years versus {eda['mean_age_retained']:.2f} years for retained customers, peaking at {age_map['50-59']['churn_rate']*100:.2f}% in the 50–59 cohort.")
    _add_bullet(doc, "Regional divergence: ", f"Germany records roughly double the churn rate ({geo_map['Germany']['churn_rate']*100:.2f}%) of France ({geo_map['France']['churn_rate']*100:.2f}%) and Spain ({geo_map['Spain']['churn_rate']*100:.2f}%).")
    _add_bullet(doc, "Weak linear predictors: ", f"CreditScore (r = {eda['target_correlations']['CreditScore']:.4f}), Tenure (r = {eda['target_correlations']['Tenure']:.4f}), EstimatedSalary (r = {eda['target_correlations']['EstimatedSalary']:.4f}), and HasCrCard (r = {eda['target_correlations']['HasCrCard']:.4f}) show minimal univariate association with churn.")

    _add_figure(doc, FIGURES_DIR / "eda_categorical_churn_rates.png", "Figure 1: Observed churn rates across Geography, Gender, Number of Products, and Active Membership.", 6.1)
    _add_figure(doc, FIGURES_DIR / "eda_age_balance_distributions.png", "Figure 2: Churn rate by Age Band and distributional comparisons for Age, Balance, and CreditScore.", 6.1)
    _add_figure(doc, FIGURES_DIR / "eda_correlation_heatmap.png", "Figure 3: Pearson correlation matrix across raw numeric and engineered features.", 5.6)

    # 3. Methodology
    _add_heading(doc, "3. Methodology and Leakage-Free Pipeline Design", level=1)
    _add_rich_paragraph(doc, 
        "To eliminate training-serving skew and prevent data leakage, all preprocessing and feature transformations were "
        "implemented in a single shared module (`src/features.py`) and encapsulated inside a scikit-learn `Pipeline`. "
        "The dataset was split 80/20 (`8,000` train / `2,000` test) using stratified sampling (`random_state=42`), preserving "
        f"a {meta['train_churn_rate']*100:.2f}% training and {meta['test_churn_rate']*100:.2f}% test churn rate. The test set "
        "remained strictly untouched throughout model selection, hyperparameter tuning, calibration testing, and threshold optimization."
    )

    fe_rows = [
        ["BalanceSalaryRatio", "0 if Balance <= 0 else Balance / (EstimatedSalary + 1)", "Captures savings relative to annual income while preventing division-by-zero on low salaries and €0 balances."],
        ["ProductDensity", "NumOfProducts / (Tenure + 1)", "Measures product adoption velocity per year of customer relationship."],
        ["EngagementProduct", "IsActiveMember * NumOfProducts", "Quantifies active product depth versus dormant multi-product holding."],
        ["AgeTenure", "Age * Tenure", "Captures customer lifecycle maturity and combined demographic-tenure stability."],
    ]
    _add_table(doc, ["Engineered Feature", "Exact Formula", "Domain Rationale"], fe_rows, font_pt=8.5)

    _add_rich_paragraph(doc, 
        "Categorical attributes (`Geography`, `Gender`) were one-hot encoded (`drop='first'`). Numeric features were standardized "
        "via `StandardScaler` exclusively inside the Logistic Regression pipeline and passed unscaled to tree-based models "
        "(Decision Tree, Random Forest, Gradient Boosting, and XGBoost). Hyperparameters for each model were tuned using "
        "`RandomizedSearchCV` (5-fold stratified CV, optimizing ROC-AUC)."
    )

    # 4. Results
    _add_heading(doc, "4. Modeling Results, Calibration, and Threshold Optimization", level=1)
    comp_rows = []
    for _, r in comp_df.iterrows():
        comp_rows.append([
            r["model"],
            f"{r['cv_roc_auc']:.4f}",
            f"{r['cv_f1']:.4f}",
            f"{r['test_accuracy']:.4f}",
            f"{r['test_precision']:.4f}",
            f"{r['test_recall']:.4f}",
            f"{r['test_f1']:.4f}",
            f"{r['test_roc_auc']:.4f}",
            f"{r['test_brier']:.4f}",
        ])
    _add_table(
        doc,
        ["Model", "CV AUC", "CV F1", "Test Acc", "Test Prec", "Test Rec", "Test F1", "Test AUC", "Test Brier"],
        comp_rows,
        font_pt=8.0,
    )

    _add_rich_paragraph(doc, 
        f"Selecting strictly by 5-fold cross-validation ROC-AUC on the training set identified **{best_model}** "
        f"(CV ROC-AUC = {cal['cv_roc_auc']:.4f}, CV Brier = {cal['cv_brier']:.5f}), virtually tied with Gradient Boosting "
        f"(CV ROC-AUC = {comp_df.loc[comp_df['model']=='Gradient Boosting', 'cv_roc_auc'].values[0]:.4f}). Notably, "
        f"all tree ensembles dramatically outperformed Logistic Regression (Test ROC-AUC = 0.7745, F1 = 0.2710) because "
        f"linear boundaries cannot capture the U-shaped `NumOfProducts` relationship or non-monotonic `Age` peak."
    )

    cal_rows = []
    for cname, cvals in meta["calibration_comparison"].items():
        cal_rows.append([
            cname,
            f"{cvals['cv_brier']:.5f}",
            f"{cvals['cv_roc_auc']:.5f}",
            f"{cvals['test_brier']:.5f}",
            f"{cvals['test_roc_auc']:.5f}",
        ])
    _add_table(doc, ["Calibration Method", "CV Brier", "CV ROC-AUC", "Test Brier", "Test ROC-AUC"], cal_rows, font_pt=8.5)

    _add_rich_paragraph(doc, 
        f"Because no synthetic oversampling or distorted class weights were applied, uncalibrated {best_model} achieved the "
        f"lowest CV Brier score ({cal['cv_brier']:.5f}) and Test Brier score ({cal['test_brier']:.5f}), beating both Platt "
        f"scaling and Isotonic regression. Consequently, raw {best_model} probabilities were retained directly."
    )
    _add_rich_paragraph(doc, 
        f"Because only {eda['churn_rate']*100:.2f}% of customers churn, the default 0.50 cutoff misses more than half of actual "
        f"churners on the test set (Recall = {m_def['recall']:.4f}, {cm_def[1][1]} TP vs {cm_def[1][0]} FN). Sweeping "
        f"thresholds from 0.15 to 0.75 on out-of-fold validation predictions maximized validation F1 ({meta['validation_threshold_metrics']['f1']:.4f}) "
        f"at **threshold = {thr:.2f}**. Applied once to the untouched test set, this threshold lifted Recall to **{m_tun['recall']:.4f}** "
        f"({cm_tun[1][1]} true churners caught, +59 over default) and F1 to **{m_tun['f1']:.4f}** at Precision = {m_tun['precision']:.4f} "
        f"(Accuracy = {m_tun['accuracy']:.4f}, TN={cm_tun[0][0]}, FP={cm_tun[0][1]}, FN={cm_tun[1][0]}, TP={cm_tun[1][1]})."
    )

    _add_figure(doc, FIGURES_DIR / "roc_pr_curves.png", "Figure 4: Untouched test-set ROC and Precision-Recall curves across all five classifiers.", 6.1)
    _add_figure(doc, FIGURES_DIR / "calibration_curve.png", "Figure 5: Probability calibration reliability diagram on the test set.", 4.8)
    _add_figure(doc, FIGURES_DIR / "threshold_tuning.png", "Figure 6: Out-of-fold validation threshold sweep justifying the 0.32 decision cutoff.", 5.2)
    _add_figure(doc, FIGURES_DIR / "confusion_matrices.png", "Figure 7: Test-set confusion matrices at default 0.50 and final tuned threshold (0.32).", 6.1)

    # 5. Explainability & Fairness
    _add_heading(doc, "5. Model Explainability, Drivers, and Fairness Audit", level=1)
    shap_rows = [
        [str(i + 1), r["feature"], f"{r['mean_abs_shap']:.4f}"]
        for i, r in enumerate(explain["top_shap_features"][:8])
    ]
    _add_table(doc, ["Rank", "Feature (Transformed)", "Mean |SHAP Value| (Log-Odds Impact)"], shap_rows, font_pt=8.5)

    _add_rich_paragraph(doc, 
        "**Critical Finding vs. Project Brief:** The project brief frames customer churn primarily around engagement and product "
        "utilization rather than demographics. However, empirical evidence from SHAP, permutation importance, and partial dependence "
        "plots shows plainly that **both demographic factors (`Age`, `Gender_Male`, `Geography_Germany`) and behavioral/product factors "
        "(`NumOfProducts`, `IsActiveMember`, `EngagementProduct`) strongly drive churn**. In particular, `Age` is the single largest "
        f"SHAP contributor (mean |SHAP| = {top_shap[0]['mean_abs_shap']:.4f}), ahead of `NumOfProducts` ({top_shap[1]['mean_abs_shap']:.4f}), "
        f"`IsActiveMember` ({top_shap[2]['mean_abs_shap']:.4f}), `Gender_Male` ({top_shap[3]['mean_abs_shap']:.4f}), and "
        f"`Geography_Germany` ({top_shap[4]['mean_abs_shap']:.4f}). Test-set permutation importance confirms `NumOfProducts` "
        "(ROC-AUC drop 0.1241) and `Age` (0.1213) dominate predictive discrimination, while `HasCrCard`, `CreditScore`, `Tenure`, "
        "and `EstimatedSalary` contribute negligible incremental ROC-AUC."
    )

    _add_figure(doc, FIGURES_DIR / "shap_summary.png", "Figure 8: Global SHAP beeswarm summary illustrating feature directionality on churn log-odds.", 5.8)
    _add_figure(doc, FIGURES_DIR / "pdp_raw_features.png", "Figure 9: Partial dependence plots for Age, NumOfProducts, Balance, and IsActiveMember.", 5.8)
    _add_figure(doc, FIGURES_DIR / "pdp_engineered_features.png", "Figure 10: Partial dependence plots for the four engineered features.", 5.8)

    fair_rows = []
    for _, r in fairness_df.iterrows():
        fair_rows.append([
            r["attribute"],
            r["group"],
            f"{int(r['count']):,}",
            f"{r['actual_churn_rate']*100:.2f}%",
            f"{r['mean_predicted_proba']*100:.2f}%",
            f"{r['precision']:.3f}",
            f"{r['recall']:.3f}",
            f"{r['f1']:.3f}",
            f"{r['roc_auc']:.3f}",
            f"{r['fpr']:.3f}",
        ])
    _add_table(
        doc,
        ["Attribute", "Group", "n", "Actual Rate", "Mean Pred", "Prec", "Rec", "F1", "ROC-AUC", "FPR"],
        fair_rows,
        font_pt=8.0,
    )
    _add_rich_paragraph(doc, 
        "Subgroup discrimination (ROC-AUC) is highly consistent across Gender (Female 0.862 vs Male 0.859) and Geography "
        "(France 0.853, Germany 0.863, Spain 0.870), and mean predicted probabilities track actual subgroup churn rates closely. "
        "However, applying a single global threshold (0.32) produces higher false-positive rates in Germany (FPR = 0.181 vs 0.075 in France) "
        "and among Female customers (FPR = 0.119 vs 0.082 for Male) due to higher underlying base churn rates. Retention teams must ensure "
        "risk flags trigger supportive outreach—never punitive credit restrictions."
    )
    _add_figure(doc, FIGURES_DIR / "fairness_comparison.png", "Figure 11: Subgroup precision, recall, F1, and ROC-AUC across Gender and Geography.", 5.8)

    # 6. Recommendations
    _add_heading(doc, "6. Strategic Retention Recommendations", level=1)
    _add_bullet(doc, "1. Urgent Audit of 3- and 4-Product Customers: ", f"Customers holding 3 ({prod_map['3.0']['churn_rate']*100:.1f}% churn) or 4 ({prod_map['4.0']['churn_rate']*100:.1f}% churn) products exhibit severe attrition. Conduct root-cause product bundling, fee, and service-friction reviews immediately.")
    _add_bullet(doc, "2. Guided Cross-Sell from 1 to 2 Products: ", f"Single-product holders churn at {prod_map['1.0']['churn_rate']*100:.1f}%, whereas two-product holders churn at just {prod_map['2.0']['churn_rate']*100:.1f}%. Target single-product customers—especially inactive ones—with tailored second-product onboarding.")
    _add_bullet(doc, "3. Dedicated Germany Retention Taskforce: ", f"With churn at {geo_map['Germany']['churn_rate']*100:.1f}% (double France and Spain), deploy localized German retention offers, competitive deposit pricing checks, and relationship check-ins.")
    _add_bullet(doc, "4. Mid-Career & Pre-Retirement Outreach (Ages 40–59): ", f"Because churn surges to {age_map['40-49']['churn_rate']*100:.1f}% (ages 40–49) and {age_map['50-59']['churn_rate']*100:.1f}% (ages 50–59), introduce wealth advisory touchpoints and loyalty benefits for mid-life high-balance customers.")
    _add_bullet(doc, "5. Dormancy Early-Warning & Tiered Outreach: ", f"Inactive customers churn at {act_map['0.0']['churn_rate']*100:.1f}% vs {act_map['1.0']['churn_rate']*100:.1f}% for active users. Integrate the Streamlit risk score (Low <25%, Medium 25–55%, High >=55%) into CRM workflows so costly human outreach focuses on High-risk and recoverable Medium-risk accounts.")

    # 7. Limitations
    _add_heading(doc, "7. Limitations and Future Work", level=1)
    _add_rich_paragraph(doc, 
        "Several limitations govern deployment: (1) `European_Bank.csv` is a single-year (2025) cross-sectional snapshot lacking "
        "longitudinal transaction velocity, customer service complaints, or competitor rate data; (2) predictive associations "
        "do not establish causality—adding a product by force will not lower churn if product complexity drove the 3–4 product "
        "attrition spike; (3) subgroup FPR disparities under a unified cutoff require ongoing regulatory fairness monitoring; and "
        "(4) periodic recalibration will be required as macroeconomic interest rates and deposit competition evolve."
    )

    # 8. Conclusion
    _add_heading(doc, "8. Conclusion", level=1)
    _add_rich_paragraph(doc, 
        f"This study demonstrates that a leakage-free, calibrated {best_model} pipeline combining domain-engineered behavioral ratios "
        f"with demographic features achieves strong churn discrimination (Test ROC-AUC = {m_tun['roc_auc']:.4f}, PR-AUC = {m_tun['pr_auc']:.4f}). "
        f"Pairing threshold optimization ({thr:.2f}) with SHAP explainability and an interactive Streamlit simulator transforms raw "
        f"customer records into transparent, auditable, and actionable retention intelligence."
    )

    docx_path = REPORTS_DIR / "research_paper.docx"
    pdf_path = REPORTS_DIR / "research_paper.pdf"
    doc.save(docx_path)
    if not _export_docx_to_pdf_via_word(docx_path, pdf_path):
        raise RuntimeError("Failed to export research_paper.docx to PDF via Word COM.")
    return docx_path, pdf_path


def build_executive_summary(artifacts: dict[str, Any]) -> tuple[Path, Path]:
    eda = artifacts["eda"]
    meta = artifacts["meta"]
    comp_df: pd.DataFrame = artifacts["comp_df"]

    best_model = meta["best_base_model"]
    thr = meta["chosen_threshold"]
    m_def = meta["final_test_metrics_default_050"]
    m_tun = meta["final_test_metrics_tuned"]
    cm_def = meta["final_confusion_matrix_050"]
    cm_tun = meta["final_confusion_matrix_tuned"]

    geo_map = {r["Geography"]: r for r in eda["by_geography"]}
    prod_map = {r["NumOfProducts"]: r for r in eda["by_num_products"]}
    act_map = {r["IsActiveMember"]: r for r in eda["by_active_member"]}
    age_map = {r["AgeBand"]: r for r in eda["by_age_band"]}

    doc = Document()
    _configure_styles(doc, compact=True)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_p.paragraph_format.space_after = Pt(2)
    r_title = title_p.add_run("EXECUTIVE SUMMARY: BANK CUSTOMER CHURN RISK SCORING SYSTEM")
    r_title.bold = True
    r_title.font.size = Pt(14)
    r_title.font.color.rgb = NAVY

    meta_p = doc.add_paragraph()
    meta_p.paragraph_format.space_after = Pt(8)
    r_meta = meta_p.add_run(
        f"Prepared for Banking Leadership & Regulatory Stakeholders  |  Dataset: {eda['n_rows']:,} Customer Accounts ({eda['year_value']})  |  Production Model: {best_model}"
    )
    r_meta.italic = True
    r_meta.font.size = Pt(9.5)
    r_meta.font.color.rgb = SLATE

    # 1. What Was Built
    _add_heading(doc, "1. What Was Built", level=1, compact=True)
    _add_rich_paragraph(doc, 
        f"We built an automated early-warning system that assigns every retail bank customer a calibrated probability of leaving "
        f"(0%–100%), classifies accounts into Low (<25%), Medium (25%–55%), and High (>=55%) risk tiers, and explains the specific "
        f"drivers behind each score. Tested on {meta['test_rows']:,} unseen customer records, the final {best_model} system achieved a "
        f"strong discrimination score (ROC-AUC = {m_tun['roc_auc']:.3f})—far ahead of the linear baseline (ROC-AUC = "
        f"{comp_df.loc[comp_df['model']=='Logistic Regression', 'test_roc_auc'].values[0]:.3f}). A live four-module Streamlit web "
        f"dashboard enables managers to score individual accounts, benchmark them against the portfolio, inspect explainability charts, "
        f"and run interactive 'what-if' retention simulations."
    )

    # 2. Key Findings
    _add_heading(doc, "2. Key Evidence-Based Findings", level=1, compact=True)
    _add_bullet(doc, "One in five customers exited: ", f"{eda['churn_rate']*100:.2f}% ({eda['churn_counts']['1']:,} of {eda['n_rows']:,}) left the bank. Predicting 'nobody leaves' would still look 80% accurate on paper—so the system is tuned to catch real churners rather than chase misleading overall accuracy.")
    _add_bullet(doc, "Two products is the retention sweet spot: ", f"Customers with 2 products churn at just {prod_map['2.0']['churn_rate']*100:.1f}%, versus {prod_map['1.0']['churn_rate']*100:.1f}% for 1 product. Critically, customers with 3 products ({prod_map['3.0']['churn_rate']*100:.1f}%) or 4 products ({prod_map['4.0']['churn_rate']*100:.1f}%) exit at alarming rates—signaling service friction or mis-sold bundles.")
    _add_bullet(doc, "Inactive accounts are nearly twice as likely to leave: ", f"Inactive members churn at {act_map['0.0']['churn_rate']*100:.1f}% compared with {act_map['1.0']['churn_rate']*100:.1f}% among active members.")
    _add_bullet(doc, "Demographics matter alongside behavior (transparent finding): ", f"Contrary to expectations that behavior alone explains exits, Age and Geography are top model drivers. Churn peaks at {age_map['50-59']['churn_rate']*100:.1f}% for ages 50–59 (vs {age_map['18-29']['churn_rate']*100:.1f}% under 30), and Germany experiences {geo_map['Germany']['churn_rate']*100:.1f}% churn—double France ({geo_map['France']['churn_rate']*100:.1f}%) and Spain ({geo_map['Spain']['churn_rate']*100:.1f}%).")

    # 3. Cost of Being Wrong & Decision Cutoff
    _add_heading(doc, "3. Balancing Retention Cost vs. Missed Departures", level=1, compact=True)
    _add_rich_paragraph(doc, 
        f"Using a standard 50% alert cutoff missed more than half of departing customers on the test set (catching {cm_def[1][1]} of 407 "
        f"churners, {m_def['recall']*100:.1f}% recall). By lowering the decision threshold to **{thr:.2f}** (validated without touching test data), "
        f"the system catches **{cm_tun[1][1]} of 407 churners ({m_tun['recall']*100:.1f}% recall)**—identifying 59 additional at-risk accounts—while "
        f"keeping false alarms manageable ({m_tun['precision']*100:.1f}% precision; {cm_tun[0][1]} false positives out of 1,593 loyal accounts). "
        f"Because losing a customer's lifetime value typically outweighs the cost of a targeted retention call or fee waiver, higher recall is financially justified."
    )

    # 4. Recommended Actions
    _add_heading(doc, "4. Recommended Retention Actions", level=1, compact=True)
    action_rows = [
        ["3–4 Product Holders", f"{prod_map['3.0']['churn_rate']*100:.1f}%–{prod_map['4.0']['churn_rate']*100:.1f}% churn", "Immediate service & fee-structure audit; resolve bundle friction.", "Immediate (0–30 days)"],
        ["Germany Market", f"{geo_map['Germany']['churn_rate']*100:.1f}% churn (2x peers)", "Deploy dedicated retention offers & deposit rate competitiveness review.", "High Priority (Q1)"],
        ["Inactive Single-Product Users", f"{act_map['0.0']['churn_rate']*100:.1f}% inactive churn", "Digital re-engagement nudges & guided cross-sell toward 2-product relationship.", "Ongoing CRM"],
        ["Mid-Life High-Balance (40–59)", f"{age_map['50-59']['churn_rate']*100:.1f}% peak churn (50–59)", "Proactive wealth check-ins & personalized loyalty perks for High-risk scores.", "High Priority (Q1)"],
    ]
    _add_table(doc, ["Target Group", "Observed Risk", "Recommended Action", "Timeline"], action_rows, font_pt=8.5)

    # 5. Risks & Governance
    _add_heading(doc, "5. Operational Risks and Governance Controls", level=1, compact=True)
    _add_rich_paragraph(doc, 
        "• Fairness & Regulatory Compliance: Model accuracy and ranking power (ROC-AUC ~0.85–0.87) are consistent across gender and country, "
        "but higher baseline churn in Germany and among women produces higher alert rates in those groups. Alerts must be used strictly for "
        "supportive retention benefits—never adverse pricing or credit denial.\n"
        "• Correlation vs. Causation: Predictions highlight risk, not automatic cures; cross-selling unsuitable products will not fix dissatisfaction.\n"
        "• Data Freshness: Because this model reflects a 2025 snapshot without transaction trends or complaint logs, quarterly monitoring and recalibration are recommended."
    )

    docx_path = REPORTS_DIR / "executive_summary.docx"
    pdf_path = REPORTS_DIR / "executive_summary.pdf"
    doc.save(docx_path)
    if not _export_docx_to_pdf_via_word(docx_path, pdf_path):
        raise RuntimeError("Failed to export executive_summary.docx to PDF via Word COM.")
    return docx_path, pdf_path


def generate_all_documents() -> dict[str, str]:
    ensure_directories()
    artifacts = _load_all_artifacts()
    rp_docx, rp_pdf = build_research_paper(artifacts)
    es_docx, es_pdf = build_executive_summary(artifacts)
    return {
        "research_paper_docx": str(rp_docx),
        "research_paper_pdf": str(rp_pdf),
        "executive_summary_docx": str(es_docx),
        "executive_summary_pdf": str(es_pdf),
    }


if __name__ == "__main__":
    outputs = generate_all_documents()
    print(json.dumps(outputs, indent=2))
