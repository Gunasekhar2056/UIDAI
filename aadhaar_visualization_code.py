import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------------

PINCODE_RISK_CSV = "pincode_risk_scores.csv"
STATE_RISK_CSV = "state_risk_profiles.csv"
CONSISTENCY_CSV = "biometric_demographic_consistency.csv"
ENROLL_STATE_CSV = "enrollment_by_state.csv"

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

sns.set(style="whitegrid", context="talk")


def load_csv(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found in current directory.")
    return pd.read_csv(path)


# ------------------------------------------------------------------
# 1. Pincode-level risk
# ------------------------------------------------------------------

def plot_pincode_risk_distribution():
    df = load_csv(PINCODE_RISK_CSV)

    if "risk_score" not in df.columns:
        raise ValueError("pincode_risk_scores.csv must contain 'risk_score'.")

    plt.figure(figsize=(10, 6))
    sns.histplot(df["risk_score"], bins=40, kde=True, color="darkred")
    plt.title("Distribution of Pincode Risk Scores")
    plt.xlabel("Risk score")
    plt.ylabel("Number of pincodes")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "pincode_risk_distribution.png"), dpi=300)
    plt.show()


def plot_top_pincode_hotspots(n=20):
    df = load_csv(PINCODE_RISK_CSV)

    if "risk_score" not in df.columns:
        raise ValueError("pincode_risk_scores.csv must contain 'risk_score'.")

    top = df.sort_values("risk_score", ascending=False).head(n)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=top,
        x="risk_score",
        y="pincode",
        hue="state",
        dodge=False,
        palette="Reds_r"
    )
    plt.title(f"Top {n} Pincodes by Risk Score")
    plt.xlabel("Risk score")
    plt.ylabel("Pincode")
    plt.legend(title="State", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "top_pincode_hotspots.png"), dpi=300)
    plt.show()


# ------------------------------------------------------------------
# 2. State-level risk (Mean + Inequality)
# ------------------------------------------------------------------

def plot_state_risk_bar(top_n=15):
    df = load_csv(STATE_RISK_CSV)

    required = ["state", "avg_risk", "gini_enrollment"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"state_risk_profiles.csv must contain '{c}' column.")

    df_sorted = df.sort_values("avg_risk", ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_sorted,
        x="avg_risk",
        y="state",
        palette="Reds"
    )
    plt.title(f"Top {top_n} States by Average Risk Score")
    plt.xlabel("Average risk score")
    plt.ylabel("State")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "state_avg_risk_bar.png"), dpi=300)
    plt.show()


def plot_state_gini_vs_mean():
    df = load_csv(STATE_RISK_CSV)

    required = ["state", "avg_risk", "gini_enrollment"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"state_risk_profiles.csv must contain '{c}' column.")

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="avg_risk",
        y="gini_enrollment",
        s=70,
        color="darkred"
    )

    for _, r in df.iterrows():
        plt.text(
            r["avg_risk"],
            r["gini_enrollment"],
            r["state"][:10],
            fontsize=8
        )

    plt.title("State-level Risk Concentration vs Inequality")
    plt.xlabel("Average risk score")
    plt.ylabel("Gini coefficient of enrollment")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "state_gini_vs_avg_risk.png"), dpi=300)
    plt.show()


# ------------------------------------------------------------------
# 3. Biometric vs demographic consistency
# ------------------------------------------------------------------

def plot_bio_vs_demo_consistency():
    df = load_csv(CONSISTENCY_CSV)

    required = ["state", "child_gap_abs", "avg_gap_pct"]
    for c in required:
        if c not in df.columns:
            raise ValueError(
                "biometric_demographic_consistency.csv must contain "
                "'state', 'child_gap_abs', 'avg_gap_pct'."
            )

    # Sort by absolute gap for clarity
    df_sorted = df.sort_values("child_gap_abs", ascending=False).head(15)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_sorted,
        x="child_gap_abs",
        y="state",
        hue="state",
        legend=False,
        palette="coolwarm"
    )

    plt.title("Top States by Absolute Child Enrollment Gap")
    plt.xlabel("Absolute child enrollment gap")
    plt.ylabel("State")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "state_child_gap_abs.png"), dpi=300)
    plt.show()

    # -------- percentage gap scatter --------

    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df,
        x="avg_gap_pct",
        y="child_gap_abs",
        s=70,
        color="darkred"
    )

    for _, r in df.iterrows():
        plt.text(
            r["avg_gap_pct"],
            r["child_gap_abs"],
            r["state"][:10],
            fontsize=8
        )

    plt.title("Child Enrollment Gap: Percentage vs Absolute")
    plt.xlabel("Average gap percentage")
    plt.ylabel("Absolute child enrollment gap")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "state_child_gap_scatter.png"), dpi=300)
    plt.show()


# ------------------------------------------------------------------
# 4. Enrollment composition
# ------------------------------------------------------------------

def plot_enrollment_child_ratio_top_states(top_n=15):
    df = load_csv(ENROLL_STATE_CSV)

    required = ["state", "total_enr", "child_total", "child_pct"]
    for c in required:
        if c not in df.columns:
            raise ValueError(
                "enrollment_by_state.csv must contain "
                "'state', 'total_enr', 'child_total', 'child_pct'."
            )

    # filter invalid / zero states
    df = df[df["total_enr"] > 0]

    # sort by child percentage
    df_sorted = df.sort_values("child_pct", ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=df_sorted,
        x="child_pct",
        y="state",
        hue="state",
        legend=False,
        palette="Blues_r"
    )

    plt.title(f"Top {top_n} States by Child Share in Enrollment")
    plt.xlabel("Child enrollment percentage")
    plt.ylabel("State")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "state_child_pct_bar.png"), dpi=300)
    plt.show()


# ------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------

def main():
    print("=" * 70)
    print("AADHAAR VISUALIZATIONS")
    print("=" * 70)

    plot_pincode_risk_distribution()
    plot_top_pincode_hotspots()

    plot_state_risk_bar()
    plot_state_gini_vs_mean()

    plot_bio_vs_demo_consistency()
    plot_enrollment_child_ratio_top_states()


if __name__ == "__main__":
    main()