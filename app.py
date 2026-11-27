"""Streamlit Web Application: Bank Customer Churn Intelligence & Risk Scoring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    FIGURES_DIR,
    METADATA_PATH,
    METRICS_DIR,
    PIPELINE_PATH,
    TEST_PREDICTIONS_PATH,
    VALID_GENDERS,
    VALID_GEOGRAPHIES,
)
from src.features import engineer_features, validate_customer_input

st.set_page_config(
    page_title="Bank Customer Churn Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_PROFILES: dict[str, dict[str, Any]] = {
    "Custom Input": {
        "CreditScore": 650,
        "Geography": "France",
        "Gender": "Female",
        "Age": 42,
        "Tenure": 3,
        "Balance": 125000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 95000.0,
    },
    "High-Risk Profile (Older, Inactive, Germany, 1 Product)": {
        "CreditScore": 610,
        "Geography": "Germany",
        "Gender": "Female",
        "Age": 52,
        "Tenure": 4,
        "Balance": 132000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 0,
        "EstimatedSalary": 110000.0,
    },
    "Borderline Profile (Mid-Age, 1 Product, Active)": {
        "CreditScore": 680,
        "Geography": "Spain",
        "Gender": "Male",
        "Age": 44,
        "Tenure": 5,
        "Balance": 95000.0,
        "NumOfProducts": 1,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 88000.0,
    },
    "Low-Risk Profile (Young, Active, 2 Products)": {
        "CreditScore": 720,
        "Geography": "France",
        "Gender": "Male",
        "Age": 31,
        "Tenure": 6,
        "Balance": 0.0,
        "NumOfProducts": 2,
        "HasCrCard": 1,
        "IsActiveMember": 1,
        "EstimatedSalary": 82000.0,
    },
}


@st.cache_resource
def load_pipeline():
    if not PIPELINE_PATH.exists():
        raise FileNotFoundError(
            f"Saved pipeline not found at {PIPELINE_PATH}. Run `python run_all.py` first."
        )
    return joblib.load(PIPELINE_PATH)


@st.cache_data
def load_metadata() -> dict[str, Any]:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    return pd.read_csv(TEST_PREDICTIONS_PATH)


@st.cache_data
def load_csv_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def classify_risk_band(prob: float, low_max: float, medium_max: float) -> tuple[str, str]:
    if prob < low_max:
        return "Low", "#2B9348"
    if prob < medium_max:
        return "Medium", "#F77F00"
    return "High", "#D1495B"


def predict_single(pipeline: Any, raw_row: dict[str, Any]) -> tuple[float, pd.DataFrame]:
    validated = validate_customer_input(raw_row)
    engineered = engineer_features(validated)
    prob = float(pipeline.predict_proba(validated)[0, 1])
    return prob, engineered


def render_sidebar_inputs() -> dict[str, Any]:
    st.sidebar.header("Customer Profile Input")
    preset = st.sidebar.selectbox("Quick Preset", list(SAMPLE_PROFILES.keys()), index=0)
    defaults = SAMPLE_PROFILES[preset]

    with st.sidebar.form("customer_profile_form", clear_on_submit=False):
        credit_score = st.number_input("Credit Score (300–850)", min_value=300, max_value=900, value=int(defaults["CreditScore"]), step=5)
        geography = st.selectbox("Geography", VALID_GEOGRAPHIES, index=VALID_GEOGRAPHIES.index(defaults["Geography"]))
        gender = st.selectbox("Gender", VALID_GENDERS, index=VALID_GENDERS.index(defaults["Gender"]))
        age = st.number_input("Age (18–100)", min_value=18, max_value=100, value=int(defaults["Age"]), step=1)
        tenure = st.number_input("Tenure (Years with Bank)", min_value=0, max_value=50, value=int(defaults["Tenure"]), step=1)
        balance = st.number_input("Account Balance (€)", min_value=0.0, max_value=10_000_000.0, value=float(defaults["Balance"]), step=1000.0, format="%.2f")
        num_products = st.selectbox("Number of Bank Products", [1, 2, 3, 4], index=[1, 2, 3, 4].index(int(defaults["NumOfProducts"])))
        has_crcard = st.radio("Has Credit Card?", [1, 0], index=0 if defaults["HasCrCard"] == 1 else 1, format_func=lambda x: "Yes (1)" if x == 1 else "No (0)", horizontal=True)
        is_active = st.radio("Active Member?", [1, 0], index=0 if defaults["IsActiveMember"] == 1 else 1, format_func=lambda x: "Active (1)" if x == 1 else "Inactive (0)", horizontal=True)
        estimated_salary = st.number_input("Estimated Annual Salary (€)", min_value=0.0, max_value=10_000_000.0, value=float(defaults["EstimatedSalary"]), step=1000.0, format="%.2f")
        st.form_submit_button("Score Customer", width="stretch", type="primary")

    return {
        "CreditScore": credit_score,
        "Geography": geography,
        "Gender": gender,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": has_crcard,
        "IsActiveMember": is_active,
        "EstimatedSalary": estimated_salary,
    }


def main() -> None:
    try:
        pipeline = load_pipeline()
        metadata = load_metadata()
        test_df = load_test_predictions()
    except Exception as exc:
        st.error(f"Startup Error: {exc}")
        st.stop()

    threshold = float(metadata["chosen_threshold"])
    low_max = float(metadata["risk_bands"]["low_max"])
    medium_max = float(metadata["risk_bands"]["medium_max"])
    best_model = metadata["best_base_model"]
    test_metrics = metadata["final_test_metrics_tuned"]

    st.title("Predictive Modeling & Risk Scoring for Bank Customer Churn")
    st.caption(
        f"Production Model: **{best_model}** ({metadata['chosen_calibration']}) | "
        f"Decision Threshold: **{threshold:.2f}** | "
        f"Test ROC-AUC: **{test_metrics['roc_auc']:.4f}** | "
        f"Test F1: **{test_metrics['f1']:.4f}**"
    )

    raw_input = render_sidebar_inputs()

    try:
        current_prob, engineered_df = predict_single(pipeline, raw_input)
    except ValueError as err:
        st.error(f"Invalid Customer Input: {err}")
        st.stop()

    risk_band, band_color = classify_risk_band(current_prob, low_max, medium_max)
    binary_flag = "HIGH CHURN RISK (EXIT = 1)" if current_prob >= threshold else "RETAINED (EXIT = 0)"

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Churn Risk Calculator",
            "2. Probability Distribution",
            "3. Feature Importance & Explainability",
            "4. What-If Scenario Simulator",
        ]
    )

    # --- TAB 1: Risk Calculator ---
    with tab1:
        st.subheader("Customer Churn Risk Assessment")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Churn Probability", f"{current_prob:.1%}")
        c2.metric("Risk Band", risk_band)
        c3.metric("Threshold Decision", "Flagged (1)" if current_prob >= threshold else "Retained (0)")
        c4.metric("Decision Threshold", f"{threshold:.2f}")

        st.markdown(
            f"""
            <div style="padding:14px 18px;border-radius:8px;border-left:6px solid {band_color};background-color:rgba(128,128,128,0.08);margin:10px 0;">
                <strong>Classification:</strong> {binary_flag} &nbsp;|&nbsp;
                <strong>Risk Tier:</strong> <span style="color:{band_color};font-weight:700;">{risk_band} Risk</span>
                (Low &lt; {low_max:.0%}, Medium {low_max:.0%}–{medium_max:.0%}, High &ge; {medium_max:.0%})
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_gauge, col_eng = st.columns([1.2, 1.0])
        with col_gauge:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=current_prob * 100,
                    number={"suffix": "%", "valueformat": ".1f"},
                    delta={"reference": threshold * 100, "suffix": " pp vs threshold"},
                    title={"text": "Predicted Churn Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": band_color},
                        "steps": [
                            {"range": [0, low_max * 100], "color": "rgba(43, 147, 72, 0.18)"},
                            {"range": [low_max * 100, medium_max * 100], "color": "rgba(247, 127, 0, 0.18)"},
                            {"range": [medium_max * 100, 100], "color": "rgba(209, 73, 91, 0.18)"},
                        ],
                        "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.8, "value": threshold * 100},
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, width="stretch")

        with col_eng:
            st.markdown("**Engineered Features Computed by Shared Pipeline**")
            eng_display = engineered_df[
                ["BalanceSalaryRatio", "ProductDensity", "EngagementProduct", "AgeTenure"]
            ].T.reset_index()
            eng_display.columns = ["Engineered Feature", "Value"]
            eng_display["Value"] = eng_display["Value"].map(lambda v: f"{v:,.4f}")
            st.dataframe(eng_display, width="stretch", hide_index=True)

            st.markdown("**Raw Customer Attributes**")
            raw_summary = pd.DataFrame(
                [{"Feature": k, "Value": str(v)} for k, v in raw_input.items()]
            )
            st.dataframe(raw_summary, width="stretch", hide_index=True, height=230)

    # --- TAB 2: Probability Distribution ---
    with tab2:
        st.subheader("Test-Set Predicted Probability Distribution (n = 2,000)")
        percentile = float((test_df["predicted_proba"] <= current_prob).mean() * 100)
        m1, m2, m3 = st.columns(3)
        m1.metric("Current Customer Score", f"{current_prob:.1%}")
        m2.metric("Percentile Among Test Customers", f"{percentile:.1f}th")
        m3.metric("Test Customers Flagged at Threshold", f"{(test_df['predicted_proba'] >= threshold).mean():.1%}")

        plot_df = test_df.copy()
        plot_df["Outcome"] = plot_df["Exited"].map({0: "Retained (0)", 1: "Churned (1)"})
        fig_hist = px.histogram(
            plot_df,
            x="predicted_proba",
            color="Outcome",
            nbins=40,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map={"Retained (0)": "#2A6F97", "Churned (1)": "#D1495B"},
            labels={"predicted_proba": "Predicted Churn Probability"},
            title="Predicted Churn Probability Distribution with Decision Threshold & Current Customer",
        )
        fig_hist.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="black",
            annotation_text=f"Threshold ({threshold:.2f})",
            annotation_position="top right",
        )
        fig_hist.add_vline(
            x=current_prob,
            line_dash="solid",
            line_color="#F77F00",
            line_width=3,
            annotation_text=f"Current ({current_prob:.1%})",
            annotation_position="top left",
        )
        fig_hist.update_layout(height=460, xaxis_range=[0, 1])
        st.plotly_chart(fig_hist, width="stretch")

        st.markdown("**Risk Tier Breakdown on Untouched Test Set**")
        tiers = pd.cut(
            test_df["predicted_proba"],
            bins=[-0.01, low_max, medium_max, 1.01],
            labels=[f"Low (<{low_max:.0%})", f"Medium ({low_max:.0%}–{medium_max:.0%})", f"High (>={medium_max:.0%})"],
        )
        tier_table = (
            test_df.assign(RiskTier=tiers)
            .groupby("RiskTier", observed=False)["Exited"]
            .agg(Customers="count", ActualChurners="sum", ObservedChurnRate="mean")
            .reset_index()
        )
        tier_table["ObservedChurnRate"] = (tier_table["ObservedChurnRate"] * 100).map("{:.1f}%".format)
        st.dataframe(tier_table, width="stretch", hide_index=True)

    # --- TAB 3: Feature Importance & Explainability ---
    with tab3:
        st.subheader("Global Drivers, SHAP Explainability & Fairness Diagnostics")
        shap_imp_df = load_csv_if_exists(METRICS_DIR / "shap_importance.csv")
        builtin_imp_df = load_csv_if_exists(METRICS_DIR / "feature_importance.csv")
        perm_imp_df = load_csv_if_exists(METRICS_DIR / "permutation_importance.csv")

        c_left, c_right = st.columns(2)
        with c_left:
            if shap_imp_df is not None:
                fig_shap_bar = px.bar(
                    shap_imp_df.sort_values("mean_abs_shap", ascending=True),
                    x="mean_abs_shap",
                    y="feature",
                    orientation="h",
                    title=f"Global Mean |SHAP| Impact ({best_model})",
                    labels={"mean_abs_shap": "Mean |SHAP Value|", "feature": ""},
                    color="mean_abs_shap",
                    color_continuous_scale="Reds",
                )
                fig_shap_bar.update_layout(coloraxis_showscale=False, height=450)
                st.plotly_chart(fig_shap_bar, width="stretch")
        with c_right:
            if builtin_imp_df is not None:
                fig_model_imp = px.bar(
                    builtin_imp_df.sort_values("model_importance", ascending=True),
                    x="model_importance",
                    y="feature",
                    orientation="h",
                    title=f"{best_model} Gain Importance",
                    labels={"model_importance": "Relative Gain Importance", "feature": ""},
                    color="model_importance",
                    color_continuous_scale="Blues",
                )
                fig_model_imp.update_layout(coloraxis_showscale=False, height=450)
                st.plotly_chart(fig_model_imp, width="stretch")

        shap_summary_img = FIGURES_DIR / "shap_summary.png"
        pdp_raw_img = FIGURES_DIR / "pdp_raw_features.png"
        fairness_img = FIGURES_DIR / "fairness_comparison.png"

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            if shap_summary_img.exists():
                st.image(str(shap_summary_img), caption="SHAP Beeswarm Summary (Test Set)", width="stretch")
        with exp_col2:
            if pdp_raw_img.exists():
                st.image(str(pdp_raw_img), caption="Partial Dependence: Age, NumOfProducts, Balance, IsActiveMember", width="stretch")

        with st.expander("Model Comparison, Permutation Importance & Demographic Fairness Tables"):
            comp_df = load_csv_if_exists(METRICS_DIR / "model_comparison.csv")
            if comp_df is not None:
                st.markdown("**5-Model Benchmark (5-Fold CV + Untouched Test Set)**")
                st.dataframe(comp_df, width="stretch", hide_index=True)
            if perm_imp_df is not None:
                st.markdown("**Test-Set Permutation Importance (ROC-AUC Drop)**")
                st.dataframe(perm_imp_df, width="stretch", hide_index=True)
            fairness_df = load_csv_if_exists(METRICS_DIR / "fairness_metrics.csv")
            if fairness_df is not None:
                st.markdown("**Fairness Audit Across Gender & Geography**")
                st.dataframe(fairness_df, width="stretch", hide_index=True)
            if fairness_img.exists():
                st.image(str(fairness_img), caption="Subgroup Performance Comparison", width="stretch")

    # --- TAB 4: What-If Simulator ---
    with tab4:
        st.subheader("What-If Retention Scenario Simulator")
        st.write(
            "Adjust controllable engagement, product, balance, and tenure levers below to simulate how "
            "retention interventions alter this customer's churn risk compared to their current baseline."
        )

        sim_col1, sim_col2 = st.columns(2)
        with sim_col1:
            sim_products = st.slider(
                "Simulated Number of Products",
                min_value=1,
                max_value=4,
                value=int(raw_input["NumOfProducts"]),
                step=1,
            )
            sim_active = st.radio(
                "Simulated Active Membership",
                [0, 1],
                index=0 if int(raw_input["IsActiveMember"]) == 0 else 1,
                format_func=lambda x: "Active Member (1)" if x == 1 else "Inactive (0)",
                horizontal=True,
            )
            sim_balance = st.slider(
                "Simulated Account Balance (€)",
                min_value=0.0,
                max_value=250000.0,
                value=float(min(raw_input["Balance"], 250000.0)),
                step=2500.0,
            )
        with sim_col2:
            sim_tenure = st.slider(
                "Simulated Tenure (Years)",
                min_value=0,
                max_value=10,
                value=int(min(raw_input["Tenure"], 10)),
                step=1,
            )
            sim_crcard = st.radio(
                "Simulated Credit Card Ownership",
                [0, 1],
                index=0 if int(raw_input["HasCrCard"]) == 0 else 1,
                format_func=lambda x: "Has Card (1)" if x == 1 else "No Card (0)",
                horizontal=True,
            )
            sim_salary = st.slider(
                "Simulated Estimated Salary (€)",
                min_value=1000.0,
                max_value=200000.0,
                value=float(np.clip(raw_input["EstimatedSalary"], 1000.0, 200000.0)),
                step=2500.0,
            )

        sim_input = dict(raw_input)
        sim_input.update(
            {
                "NumOfProducts": sim_products,
                "IsActiveMember": sim_active,
                "Balance": sim_balance,
                "Tenure": sim_tenure,
                "HasCrCard": sim_crcard,
                "EstimatedSalary": sim_salary,
            }
        )

        try:
            sim_prob, _ = predict_single(pipeline, sim_input)
        except ValueError as err:
            st.error(f"Simulation Input Error: {err}")
            st.stop()

        delta_pp = (sim_prob - current_prob) * 100
        sim_band, sim_color = classify_risk_band(sim_prob, low_max, medium_max)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Baseline Probability", f"{current_prob:.1%}", help="From sidebar profile")
        k2.metric("Simulated Probability", f"{sim_prob:.1%}", delta=f"{delta_pp:+.1f} pp", delta_color="inverse")
        k3.metric("Simulated Risk Band", f"{risk_band} -> {sim_band}")
        k4.metric(
            "Flag Status Change",
            "Flagged (1)" if sim_prob >= threshold else "Retained (0)",
            delta="Cleared!" if (current_prob >= threshold and sim_prob < threshold) else ("Triggered!" if (current_prob < threshold and sim_prob >= threshold) else "Unchanged"),
            delta_color="off",
        )

        comp_bar = pd.DataFrame(
            {
                "Scenario": ["Baseline Profile", "Simulated What-If"],
                "Churn Probability (%)": [current_prob * 100, sim_prob * 100],
            }
        )
        fig_comp = px.bar(
            comp_bar,
            x="Scenario",
            y="Churn Probability (%)",
            color="Scenario",
            text_auto=".1f",
            color_discrete_map={"Baseline Profile": "#6C757D", "Simulated What-If": sim_color},
            title="Baseline vs. Simulated Churn Probability",
        )
        fig_comp.add_hline(y=threshold * 100, line_dash="dash", line_color="black", annotation_text=f"Threshold ({threshold*100:.0f}%)")
        fig_comp.update_layout(yaxis_range=[0, 100], showlegend=False, height=360)
        st.plotly_chart(fig_comp, width="stretch")


if __name__ == "__main__":
    main()
