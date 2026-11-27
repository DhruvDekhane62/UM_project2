"""Exploratory Data Analysis (EDA) script generating figures and verified summary stats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_PATH, FIGURES_DIR, METRICS_DIR, RAW_DATA_FALLBACK, TARGET_COL, ensure_directories
from src.features import engineer_features

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def load_dataset(path: Path | None = None) -> pd.DataFrame:
    """Load European_Bank.csv from data/ or project root fallback."""
    target = path or (DATA_PATH if DATA_PATH.exists() else RAW_DATA_FALLBACK)
    if not target.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH} or {RAW_DATA_FALLBACK}")
    return pd.read_csv(target)


def run_eda() -> dict[str, Any]:
    """Run full EDA, save figures to reports/figures/, and return summary metrics."""
    ensure_directories()
    df = load_dataset()

    # Basic audit
    n_rows, n_cols = df.shape
    missing = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    duplicates = int(df.duplicated().sum())
    unique_customer_ids = int(df["CustomerId"].nunique()) if "CustomerId" in df.columns else None
    dtypes = {col: str(dt) for col, dt in df.dtypes.items()}
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]

    churn_counts = df[TARGET_COL].value_counts().to_dict()
    churn_rate = float(df[TARGET_COL].mean())

    # Age bands
    df_eda = engineer_features(df)
    df_eda[TARGET_COL] = df[TARGET_COL].values
    df_eda["AgeBand"] = pd.cut(
        df_eda["Age"],
        bins=[17, 29, 39, 49, 59, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60+"],
    )

    def group_churn(col: str) -> list[dict[str, Any]]:
        grouped = (
            df_eda.groupby(col, observed=False)[TARGET_COL]
            .agg(count="count", churned="sum", churn_rate="mean")
            .reset_index()
        )
        records = []
        for _, r in grouped.iterrows():
            records.append(
                {
                    col: str(r[col]),
                    "count": int(r["count"]),
                    "churned": int(r["churned"]),
                    "churn_rate": round(float(r["churn_rate"]), 4),
                }
            )
        return records

    zero_balance_mask = df_eda["Balance"] == 0
    zero_balance_stats = {
        "zero_balance_count": int(zero_balance_mask.sum()),
        "zero_balance_pct": round(float(zero_balance_mask.mean()), 4),
        "zero_balance_churn_rate": round(float(df_eda.loc[zero_balance_mask, TARGET_COL].mean()), 4),
        "positive_balance_churn_rate": round(float(df_eda.loc[~zero_balance_mask, TARGET_COL].mean()), 4),
    }

    numeric_summary = (
        df_eda.select_dtypes(include=[np.number])
        .describe()
        .T[["mean", "std", "min", "50%", "max"]]
        .round(4)
        .to_dict(orient="index")
    )

    corr_cols = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
        "BalanceSalaryRatio",
        "ProductDensity",
        "EngagementProduct",
        "AgeTenure",
        TARGET_COL,
    ]
    corr_matrix = df_eda[corr_cols].corr()
    target_corrs = {
        k: round(float(v), 4)
        for k, v in corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False).items()
    }

    # --- Figure 1: Target distribution ---
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=150)
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = ["Retained (0)", "Churned (1)"]
    colors = ["#2A6F97", "#D1495B"]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="black", linewidth=0.6)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / n_rows * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 150,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.set_ylabel("Number of Customers")
    ax.set_title("Customer Churn Distribution (European_Bank.csv, n=10,000)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_target_distribution.png", dpi=150)
    plt.close(fig)

    # --- Figure 2: Churn rate by Geography, Gender, NumOfProducts, IsActiveMember ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), dpi=150)
    panels = [
        ("Geography", "Churn Rate by Geography"),
        ("Gender", "Churn Rate by Gender"),
        ("NumOfProducts", "Churn Rate by Number of Products"),
        ("IsActiveMember", "Churn Rate by Active Membership (0=Inactive, 1=Active)"),
    ]
    for ax, (col, title) in zip(axes.flat, panels):
        grp = (
            df_eda.groupby(col, observed=False)[TARGET_COL]
            .agg(["mean", "count"])
            .reset_index()
        )
        x_labels = [str(v) for v in grp[col]]
        rates = grp["mean"].values * 100
        bar_colors = sns.color_palette("crest", len(x_labels)) if col != "NumOfProducts" else ["#2A6F97", "#43AA8B", "#F9C74F", "#D1495B"]
        bars = ax.bar(x_labels, rates, color=bar_colors, edgecolor="black", linewidth=0.6, width=0.55)
        ax.axhline(churn_rate * 100, color="#555555", linestyle="--", linewidth=1.1, label=f"Overall ({churn_rate*100:.2f}%)")
        for bar, rate, cnt in zip(bars, rates, grp["count"].values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{rate:.1f}%\n(n={cnt:,})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.set_ylim(0, max(rates) * 1.25 + 5)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_title(title, fontweight="bold")
        ax.legend(loc="upper right", fontsize=8)
    fig.suptitle("Churn Rates Across Key Segments", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_categorical_churn_rates.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Age bands & numeric distributions ---
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), dpi=150)

    age_grp = df_eda.groupby("AgeBand", observed=False)[TARGET_COL].agg(["mean", "count"]).reset_index()
    bars = axes[0, 0].bar(
        age_grp["AgeBand"].astype(str),
        age_grp["mean"] * 100,
        color="#D1495B",
        alpha=0.85,
        edgecolor="black",
        linewidth=0.6,
    )
    axes[0, 0].axhline(churn_rate * 100, color="#333333", linestyle="--", linewidth=1.0)
    for bar, r, cnt in zip(bars, age_grp["mean"] * 100, age_grp["count"]):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{r:.1f}%\n(n={cnt:,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    axes[0, 0].set_ylim(0, max(age_grp["mean"] * 100) * 1.25)
    axes[0, 0].set_title("Churn Rate by Age Band", fontweight="bold")
    axes[0, 0].set_ylabel("Churn Rate (%)")
    axes[0, 0].set_xlabel("Age Band")

    sns.kdeplot(data=df_eda, x="Age", hue=TARGET_COL, fill=True, common_norm=False, palette={0: "#2A6F97", 1: "#D1495B"}, ax=axes[0, 1])
    axes[0, 1].set_title("Age Distribution by Churn Status", fontweight="bold")
    axes[0, 1].legend(title="Exited", labels=["Churned (1)", "Retained (0)"])

    sns.histplot(data=df_eda, x="Balance", hue=TARGET_COL, bins=30, stat="density", common_norm=False, palette={0: "#2A6F97", 1: "#D1495B"}, alpha=0.5, ax=axes[1, 0])
    axes[1, 0].set_title("Account Balance Distribution by Churn Status", fontweight="bold")

    sns.boxplot(data=df_eda, x=TARGET_COL, y="CreditScore", palette={"0": "#2A6F97", "1": "#D1495B"}, hue=df_eda[TARGET_COL].astype(str), legend=False, ax=axes[1, 1])
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["Retained (0)", "Churned (1)"])
    axes[1, 1].set_title("Credit Score vs Churn Status", fontweight="bold")

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_age_balance_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Correlation heatmap ---
    fig, ax = plt.subplots(figsize=(11, 8.5), dpi=150)
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Matrix: Raw & Engineered Features vs Exited", fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 5: Engineered features vs Churn ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    eng_specs = [
        ("BalanceSalaryRatio", "Balance-to-Salary Ratio (capped at 95th pct)", True),
        ("ProductDensity", "Product Density = NumOfProducts / (Tenure + 1)", False),
        ("EngagementProduct", "Engagement × Products", False),
        ("AgeTenure", "Age × Tenure", False),
    ]
    for ax, (col, title, clip_95) in zip(axes.flat, eng_specs):
        plot_df = df_eda[[col, TARGET_COL]].copy()
        if clip_95:
            cap = plot_df[col].quantile(0.95)
            plot_df[col] = plot_df[col].clip(upper=cap)
        sns.boxplot(
            data=plot_df,
            x=df_eda[TARGET_COL].astype(str),
            y=col,
            hue=df_eda[TARGET_COL].astype(str),
            palette={"0": "#2A6F97", "1": "#D1495B"},
            legend=False,
            ax=ax,
        )
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Retained (0)", "Churned (1)"])
        ax.set_xlabel("")
        ax.set_title(title, fontweight="bold")
    fig.suptitle("Engineered Features by Churn Status", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_engineered_features.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    summary: dict[str, Any] = {
        "n_rows": n_rows,
        "n_cols": n_cols,
        "missing_values": missing,
        "total_missing": int(sum(missing.values())),
        "duplicate_rows": duplicates,
        "unique_customer_ids": unique_customer_ids,
        "dtypes": dtypes,
        "constant_columns": constant_cols,
        "year_value": int(df["Year"].iloc[0]) if "Year" in df.columns else None,
        "churn_counts": {str(k): int(v) for k, v in churn_counts.items()},
        "churn_rate": round(churn_rate, 4),
        "by_geography": group_churn("Geography"),
        "by_gender": group_churn("Gender"),
        "by_age_band": group_churn("AgeBand"),
        "by_num_products": group_churn("NumOfProducts"),
        "by_active_member": group_churn("IsActiveMember"),
        "by_has_credit_card": group_churn("HasCrCard"),
        "zero_balance": zero_balance_stats,
        "numeric_summary": numeric_summary,
        "target_correlations": target_corrs,
        "mean_age_retained": round(float(df_eda.loc[df_eda[TARGET_COL] == 0, "Age"].mean()), 2),
        "mean_age_churned": round(float(df_eda.loc[df_eda[TARGET_COL] == 1, "Age"].mean()), 2),
        "mean_balance_retained": round(float(df_eda.loc[df_eda[TARGET_COL] == 0, "Balance"].mean()), 2),
        "mean_balance_churned": round(float(df_eda.loc[df_eda[TARGET_COL] == 1, "Balance"].mean()), 2),
    }

    with open(METRICS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
