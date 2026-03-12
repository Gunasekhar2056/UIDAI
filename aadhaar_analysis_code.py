import pandas as pd
import numpy as np

# -------------------------------------------------
# CONFIG
# -------------------------------------------------

# Raw input file names
BIOMETRIC_FILES = [
    "api_data_aadhar_biometric_500000_1000000.csv",
    "api_data_aadhar_biometric_1000000_1500000.csv",
    "api_data_aadhar_biometric_1500000_1861108.csv",
]

DEMOGRAPHIC_FILES = [
    "api_data_aadhar_demographic_500000_1000000.csv",
    "api_data_aadhar_demographic_1000000_1500000.csv",
    "api_data_aadhar_demographic_1500000_2000000.csv",
    "api_data_aadhar_demographic_2000000_2071700.csv",
]

ENROLMENT_FILES = [
    "api_data_aadhar_enrolment_500000_1000000.csv",
    "api_data_aadhar_enrolment_1000000_1006029.csv",
]

# Output CSVs
OUT_PINCODE_RISK = "pincode_risk_scores.csv"
OUT_STATE_RISK = "state_risk_profiles.csv"
OUT_CONSISTENCY = "biometric_demographic_consistency.csv"
OUT_ENROL_STATE = "enrollment_by_state.csv"


# -------------------------------------------------
# HELPERS
# -------------------------------------------------

def parse_date(df, col="date"):
    df[col] = pd.to_datetime(df[col], dayfirst=True, errors="coerce")
    return df


def load_and_concat(files, kind):
    dfs = []
    for f in files:
        print(f"  - Loading {kind}: {f}")
        df = pd.read_csv(f)
        dfs.append(df)
    out = pd.concat(dfs, ignore_index=True)
    print(f"    → {kind} combined shape: {out.shape}")
    return out


def compute_gini(x):
    """Gini coefficient for a 1D array-like."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    x = x[x >= 0]
    if x.size == 0:
        return 0.0
    x_sorted = np.sort(x)
    n = x_sorted.size
    cum_x = np.cumsum(x_sorted)
    gini = (n + 1 - 2 * (cum_x.sum() / cum_x[-1]) / n)
    return gini


# -------------------------------------------------
# MAIN
# -------------------------------------------------

def main():
    print("=" * 80)
    print("AADHAAR COMPREHENSIVE DATA ANALYSIS")
    print("=" * 80)

    # --------------------------
    # 1. LOAD RAW DATA
    # --------------------------
    print("\n[STEP 1] Loading datasets...")

    bio = load_and_concat(BIOMETRIC_FILES, "biometric")
    demo = load_and_concat(DEMOGRAPHIC_FILES, "demographic")
    enr = load_and_concat(ENROLMENT_FILES, "enrolment")

    # Standardise column names
    bio.columns = [c.strip().lower() for c in bio.columns]
    demo.columns = [c.strip().lower() for c in demo.columns]
    enr.columns = [c.strip().lower() for c in enr.columns]

    def get_col(df, candidates):
        for c in candidates:
            if c in df.columns:
                return c
        raise KeyError(f"Could not find any of {candidates} in columns: {df.columns.tolist()}")

    date_bio = get_col(bio, ["date"])
    state_bio = get_col(bio, ["state"])
    dist_bio = get_col(bio, ["district"])
    pin_bio = get_col(bio, ["pincode", "pincode "])
    bio_5_17 = get_col(bio, ["bio_age_5_17", "bioage517"])
    bio_17p = get_col(bio, ["bio_age_17_greater", "bio_age_17_", "bioage17"])

    date_demo = get_col(demo, ["date"])
    state_demo = get_col(demo, ["state"])
    dist_demo = get_col(demo, ["district"])
    pin_demo = get_col(demo, ["pincode", "pincode "])
    demo_5_17 = get_col(demo, ["demo_age_5_17", "demoage517"])
    demo_17p = get_col(demo, ["demo_age_17_greater", "demo_age_17_", "demoage17"])

    date_enr = get_col(enr, ["date"])
    state_enr = get_col(enr, ["state"])
    dist_enr = get_col(enr, ["district"])
    pin_enr = get_col(enr, ["pincode", "pincode "])
    age_0_5 = get_col(enr, ["age_0_5", "age05"])
    age_5_17 = get_col(enr, ["age_5_17", "age517"])
    age_18p = get_col(enr, ["age_18_greater", "age18greater"])

    # Keep only needed columns
    bio = bio[[date_bio, state_bio, dist_bio, pin_bio, bio_5_17, bio_17p]].copy()
    demo = demo[[date_demo, state_demo, dist_demo, pin_demo, demo_5_17, demo_17p]].copy()
    enr = enr[[date_enr, state_enr, dist_enr, pin_enr, age_0_5, age_5_17, age_18p]].copy()

    # Rename to a consistent schema
    bio.columns = ["date", "state", "district", "pincode", "bio_age_5_17", "bio_age_17p"]
    demo.columns = ["date", "state", "district", "pincode", "demo_age_5_17", "demo_age_17p"]
    enr.columns = ["date", "state", "district", "pincode", "age_0_5", "age_5_17", "age_18p"]

    # --------------------------
    # 2. CLEANING
    # --------------------------
    print("\n[STEP 2] Data cleaning and validation...")

    # Drop obvious nulls in key fields
    for name, df in [("biometric", bio), ("demographic", demo), ("enrolment", enr)]:
        before = len(df)
        df.dropna(subset=["state", "district", "pincode"], inplace=True)
        after = len(df)
        print(f"  {name}: dropped {before - after} rows with null state/district/pincode")

    # Convert types
    bio = parse_date(bio, "date")
    demo = parse_date(demo, "date")
    enr = parse_date(enr, "date")

    for col in ["pincode"]:
        for df in [bio, demo, enr]:
            df[col] = df[col].astype(str).str.strip()

    num_cols_bio = ["bio_age_5_17", "bio_age_17p"]
    num_cols_demo = ["demo_age_5_17", "demo_age_17p"]
    num_cols_enr = ["age_0_5", "age_5_17", "age_18p"]

    for col in num_cols_bio:
        bio[col] = pd.to_numeric(bio[col], errors="coerce").fillna(0).astype(int)
    for col in num_cols_demo:
        demo[col] = pd.to_numeric(demo[col], errors="coerce").fillna(0).astype(int)
    for col in num_cols_enr:
        enr[col] = pd.to_numeric(enr[col], errors="coerce").fillna(0).astype(int)

    # Deduplicate on (date, state, district, pincode)
    def dedup(df, name):
        before = len(df)
        df = df.drop_duplicates(subset=["date", "state", "district", "pincode"])
        after = len(df)
        print(f"  {name}: removed {before - after} duplicate rows")
        return df

    bio = dedup(bio, "biometric")
    demo = dedup(demo, "demographic")
    enr = dedup(enr, "enrolment")

    # --------------------------
    # 3. FEATURE ENGINEERING
    # --------------------------
    print("\n[STEP 3] Feature engineering...")

    # Biometric totals and ratios
    bio["bio_total"] = bio["bio_age_5_17"] + bio["bio_age_17p"]
    bio["bio_child_ratio"] = np.where(
        bio["bio_total"] > 0,
        bio["bio_age_5_17"] / bio["bio_total"],
        0.0,
    )

    # Demographic totals and ratios
    demo["demo_total"] = demo["demo_age_5_17"] + demo["demo_age_17p"]
    demo["demo_child_ratio"] = np.where(
        demo["demo_total"] > 0,
        demo["demo_age_5_17"] / demo["demo_total"],
        0.0,
    )

    # Enrollment totals and child ratio
    enr["total_enrollment"] = enr["age_0_5"] + enr["age_5_17"] + enr["age_18p"]
    enr["child_ratio"] = np.where(
        enr["total_enrollment"] > 0,
        (enr["age_0_5"] + enr["age_5_17"]) / enr["total_enrollment"],
        0.0,
    )

    # --------------------------
    # 4. MERGE BIOMETRIC + DEMOGRAPHIC
    # --------------------------
    print("\n[STEP 4] Merging biometric and demographic (for consistency)...")

    on_keys = ["date", "state", "district", "pincode"]

    merged_bd = pd.merge(
        bio,
        demo,
        on=on_keys,
        how="outer",
        suffixes=("_bio", "_demo"),
    )

    # Fill NaNs with 0 for counts, keep NaT for date as is
    for col in [
        "bio_age_5_17",
        "bio_age_17p",
        "bio_total",
        "bio_child_ratio",
        "demo_age_5_17",
        "demo_age_17p",
        "demo_total",
        "demo_child_ratio",
    ]:
        if col in merged_bd.columns:
            merged_bd[col] = merged_bd[col].fillna(0)

    # Consistency metrics
    merged_bd["gap_child_abs"] = (merged_bd["bio_age_5_17"] - merged_bd["demo_age_5_17"]).abs()
    merged_bd["gap_total_abs"] = (merged_bd["bio_total"] - merged_bd["demo_total"]).abs()
    merged_bd["gap_ratio_abs"] = (merged_bd["bio_child_ratio"] - merged_bd["demo_child_ratio"]).abs()

    # --------------------------
    # 5. AGGREGATE BY PINCODE + STATE
    # --------------------------
    print("\n[STEP 5] Aggregating to pincode level...")

    # Aggregate biometric+demo to pincode level
    agg_bd_pin = (
        merged_bd.groupby(["state", "district", "pincode"], as_index=False)
        .agg(
            bio_5_17_sum=("bio_age_5_17", "sum"),
            bio_17p_sum=("bio_age_17p", "sum"),
            demo_5_17_sum=("demo_age_5_17", "sum"),
            demo_17p_sum=("demo_age_17p", "sum"),
            gap_child_abs_sum=("gap_child_abs", "sum"),
            gap_total_abs_sum=("gap_total_abs", "sum"),
            gap_ratio_abs_mean=("gap_ratio_abs", "mean"),
        )
    )

    agg_bd_pin["bio_total_sum"] = agg_bd_pin["bio_5_17_sum"] + agg_bd_pin["bio_17p_sum"]
    agg_bd_pin["demo_total_sum"] = agg_bd_pin["demo_5_17_sum"] + agg_bd_pin["demo_17p_sum"]

    # Aggregate enrolment to pincode level
    agg_enr_pin = (
        enr.groupby(["state", "district", "pincode"], as_index=False)
        .agg(
            total_enrollment_sum=("total_enrollment", "sum"),
            age_0_5_sum=("age_0_5", "sum"),
            age_5_17_sum=("age_5_17", "sum"),
            age_18p_sum=("age_18p", "sum"),
        )
    )
    agg_enr_pin["child_enr_sum"] = agg_enr_pin["age_0_5_sum"] + agg_enr_pin["age_5_17_sum"]
    agg_enr_pin["child_enr_ratio"] = np.where(
        agg_enr_pin["total_enrollment_sum"] > 0,
        agg_enr_pin["child_enr_sum"] / agg_enr_pin["total_enrollment_sum"],
        0.0,
    )

    # Merge pincode-level BD + enrolment
    pin = pd.merge(
        agg_bd_pin,
        agg_enr_pin,
        on=["state", "district", "pincode"],
        how="outer",
    )

    # Fill NaNs for numeric columns with 0
    num_cols_pin = pin.select_dtypes(include=[np.number]).columns
    pin[num_cols_pin] = pin[num_cols_pin].fillna(0)

    # --------------------------
    # 6. RISK SCORE CALCULATION
    # --------------------------
    print("\n[STEP 6] Calculating pincode-level risk scores...")

    # Enrollment risk relative to district median
    # Compute district-level median enrollment
    dist_enr = (
        agg_enr_pin.groupby(["state", "district"])["total_enrollment_sum"]
        .median()
        .reset_index()
        .rename(columns={"total_enrollment_sum": "district_enr_median"})
    )

    pin = pd.merge(pin, dist_enr, on=["state", "district"], how="left")

    pin["district_enr_median"] = pin["district_enr_median"].replace(0, np.nan)
    pin["enrollment_risk"] = 1.0 - (
        pin["total_enrollment_sum"] / pin["district_enr_median"]
    )
    pin["enrollment_risk"] = pin["enrollment_risk"].clip(lower=0).fillna(0)

    # Quality risk: scaled absolute total gap
    # Use 75th percentile as "expected" gap to normalise
    if (pin["gap_total_abs_sum"] > 0).sum() > 0:
        expected_gap = np.percentile(pin["gap_total_abs_sum"], 75)
        if expected_gap == 0:
            expected_gap = 1.0
    else:
        expected_gap = 1.0

    pin["quality_risk"] = pin["gap_total_abs_sum"] / expected_gap
    pin["quality_risk"] = pin["quality_risk"].clip(upper=3)  # cap outliers
    pin["quality_risk"] = pin["quality_risk"] / 3.0  # normalise to 0-1

    # Consistency risk: ratio gap relative to district mean
    dist_ratio = (
        agg_bd_pin.groupby(["state", "district"])["gap_ratio_abs_mean"]
        .mean()
        .reset_index()
        .rename(columns={"gap_ratio_abs_mean": "dist_gap_ratio_mean"})
    )
    pin = pd.merge(pin, dist_ratio, on=["state", "district"], how="left")

    pin["dist_gap_ratio_mean"] = pin["dist_gap_ratio_mean"].replace(0, np.nan)
    pin["consistency_risk"] = (
        pin["gap_ratio_abs_mean"] / pin["dist_gap_ratio_mean"]
    )
    pin["consistency_risk"] = pin["consistency_risk"].replace([np.inf, -np.inf], np.nan).fillna(0)
    pin["consistency_risk"] = pin["consistency_risk"].clip(upper=3) / 3.0

    # Composite risk score 0–100
    pin["risk_score"] = (
        0.50 * pin["enrollment_risk"]
        + 0.30 * pin["quality_risk"]
        + 0.20 * pin["consistency_risk"]
    ) * 100.0

    # Basic sanity
    pin["risk_score"] = pin["risk_score"].clip(0, 100)

    # --------------------------
    # 7. STATE-LEVEL METRICS
    # --------------------------
    print("\n[STEP 7] Aggregating to state level...")

    # State-level child % from enrolment
    enr_state = (
        enr.groupby("state")
        .agg(
            total_enr=("total_enrollment", "sum"),
            child_enr=("age_0_5", "sum"),
            child_5_17=("age_5_17", "sum"),
        )
        .reset_index()
    )
    enr_state["child_total"] = enr_state["child_enr"] + enr_state["child_5_17"]
    enr_state["child_pct"] = np.where(
        enr_state["total_enr"] > 0,
        enr_state["child_total"] * 100 / enr_state["total_enr"],
        0.0,
    )

    # State-level risk summary
    state_risk = (
        pin.groupby("state")
        .agg(
            avg_risk=("risk_score", "mean"),
            max_risk=("risk_score", "max"),
            min_risk=("risk_score", "min"),
            total_enrollment=("total_enrollment_sum", "sum"),
        )
        .reset_index()
    )

    # Gini coefficient per state for enrolment
    def state_gini(group):
        return compute_gini(group["total_enrollment_sum"].values)

    gini_state = (
        pin.groupby("state")
        .apply(state_gini)
        .reset_index(name="gini_enrollment")
    )

    state_risk = pd.merge(state_risk, gini_state, on="state", how="left")

    # Consistency summary per state
    cons_state = (
        agg_bd_pin.groupby("state")
        .agg(
            child_gap_abs=("gap_child_abs_sum", "sum"),
            avg_gap_pct=("gap_total_abs_sum", "mean"),
        )
        .reset_index()
    )

    # --------------------------
    # 8. SAVE OUTPUTS
    # --------------------------
    print("\n[STEP 8] Saving output CSV files...")

    # Sort pincode risk descending
    pin_sorted = pin.sort_values("risk_score", ascending=False).reset_index(drop=True)
    pin_out_cols = [
        "state", "district", "pincode",
        "total_enrollment_sum",
        "bio_total_sum", "demo_total_sum",
        "gap_child_abs_sum", "gap_total_abs_sum", "gap_ratio_abs_mean",
        "enrollment_risk", "quality_risk", "consistency_risk",
        "risk_score",
    ]
    pin_sorted[pin_out_cols].to_csv(OUT_PINCODE_RISK, index=False)

    state_risk_sorted = state_risk.sort_values("avg_risk", ascending=False)
    state_risk_sorted.to_csv(OUT_STATE_RISK, index=False)

    cons_state.to_csv(OUT_CONSISTENCY, index=False)
    enr_state[["state", "total_enr", "child_total", "child_pct"]].to_csv(
        OUT_ENROL_STATE, index=False
    )

    print(f"  → Saved {OUT_PINCODE_RISK}")
    print(f"  → Saved {OUT_STATE_RISK}")
    print(f"  → Saved {OUT_CONSISTENCY}")
    print(f"  → Saved {OUT_ENROL_STATE}")

    print("\nAnalysis complete.")


if __name__ == "__main__":
    main()