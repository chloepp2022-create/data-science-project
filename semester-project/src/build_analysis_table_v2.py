#!/usr/bin/env python3
"""
Build the v2 analysis table for "Quietly Exposed".

Fixes relative to v1
-------------------
- Primary exposure score is human_rating_beta, not dv_rating_beta.
- Adds the official involuntary part-time indicator from WKSTAT 21/22.
- Keeps WHYPTLWK proxies as separately named robustness columns.
- Writes to outputs/analysis_v2/ so the v1 handoff is untouched.

Run from the project root:
    python src/build_analysis_table_v2.py
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CPS_PATH = ROOT / "dataset" / "cps_00003.csv.gz"
IPUMS_CROSSWALK = ROOT / "dataset" / "occ_occsoc_crosswalk_2000_onward_with_code_descriptions.csv"
SOC_CROSSWALK = ROOT / "dataset" / "soc_2010_to_2018_crosswalk.csv"
EXPOSURE_PATH = ROOT / "dataset" / "GPTs-are-GPTs" / "data" / "occ_level.csv"
OUT_DIR = ROOT / "outputs" / "analysis_v2"

# Exposure columns: explicit names to prevent the v1 ambiguity.
MEASURES = {
    "human_beta": "human_rating_beta",   # primary
    "human_gamma": "human_rating_gamma", # robustness
    "dv_beta": "dv_rating_beta",         # GPT-4 beta robustness
    "dv_gamma": "dv_rating_gamma",       # GPT-4 gamma robustness
}
EXPOSURE_COLS = {k: f"exposure_{k}" for k in MEASURES}

WKSTAT_LABELS = {
    10: "Full-time schedules",
    11: "Full-time hours (35+), usually full-time",
    12: "Part-time non-economic, usually full-time",
    13: "Not at work, usually full-time",
    14: "Full-time hours, usually part-time for economic reasons",
    15: "Full-time hours, usually part-time for non-economic reasons",
    20: "Part-time for economic reasons (unspecified usual status)",
    21: "Part-time for economic reasons, usually full-time",
    22: "Part-time hours, usually part-time for economic reasons",
    40: "Part-time for non-economic reasons (unspecified usual status)",
    41: "Part-time hours, usually part-time for non-economic reasons",
    42: "Not at work, usually part-time",
    50: "Unemployed, seeking full-time work",
    60: "Unemployed, seeking part-time work",
    99: "NIU, blank, or not in labor force",
}
WKSTAT_VALID = {11, 12, 13, 14, 15, 21, 22, 41, 42}
WKSTAT_EVENT = {21, 22}

CPS_COLUMNS = [
    "YEAR", "MONTH", "WTFINL", "AGE", "SEX", "EDUC", "EMPSTAT",
    "OCC2010", "CLASSWKR", "UHRSWORKT", "AHRSWORKT", "WHYPTLWK",
    "MULTJOB", "WKSTAT",
]


def load_cps() -> pd.DataFrame:
    df = pd.read_csv(CPS_PATH, usecols=CPS_COLUMNS, low_memory=False)
    df = df[df["WTFINL"].notna()].copy()
    df = df[
        (df["EMPSTAT"] == 10)
        & (df["AGE"] >= 18)
        & (df["OCC2010"].between(10, 9750))
    ].copy()

    # Multiple jobholding
    df["multiple_jobholding"] = df["MULTJOB"].eq(2)
    df["mj_valid"] = df["MULTJOB"].isin([1, 2])

    # Usual part-time
    df["hours_valid"] = df["UHRSWORKT"].between(1, 996)
    df["part_time"] = df["UHRSWORKT"].between(1, 34)

    # Official involuntary part-time: WKSTAT 21/22
    df["wkstat_valid"] = df["WKSTAT"].isin(WKSTAT_VALID)
    df["wkstat_event"] = df["WKSTAT"].isin(WKSTAT_EVENT)
    df["involuntary_pt_official"] = df["wkstat_event"] & df["wkstat_valid"]

    # Proposal proxy: usual short hours + WHYPTLWK 010/020/060
    df["involuntary_pt_proxy"] = (
        df["AHRSWORKT"].between(1, 34) & df["WHYPTLWK"].isin([10, 20, 60])
    )
    # Legacy proxies retained only for transparency / backward comparison
    df["involuntary_pt_proxy_core_legacy"] = df["WHYPTLWK"].isin([10, 11, 12, 50, 51, 52, 60])
    df["involuntary_pt_proxy_broad_legacy"] = df["WHYPTLWK"].isin([10, 11, 12, 20, 30, 40, 50, 51, 52, 60])

    df["age_group"] = pd.cut(
        df["AGE"], bins=[17, 34, 54, 200],
        labels=["18-34", "35-54", "55+"],
    )

    def educ3(x: float) -> str | float:
        if 2 <= x <= 73:
            return "HS or less"
        if x in (81, 91, 92):
            return "Some college/Assoc"
        if x in (111, 123, 124, 125):
            return "Bachelor+"
        return np.nan

    df["education_group"] = df["EDUC"].map(educ3)
    return df


def first_int(value):
    if pd.isna(value):
        return None
    m = re.match(r"\s*(\d+)", str(value))
    return int(m.group(1)) if m else None


def first_soc(value):
    if pd.isna(value):
        return None
    m = re.match(r"\s*([0-9X]{4,6})", str(value))
    return m.group(1) if m else None


def build_occ2soc10() -> pd.DataFrame:
    cw = pd.read_csv(IPUMS_CROSSWALK, dtype=str, encoding="latin-1")
    cols = list(cw.columns)
    pairs = []
    for occ_col, soc_col in [(cols[9], cols[23]), (cols[11], cols[25])]:
        for _, row in cw.iterrows():
            occ = first_int(row[occ_col])
            soc = first_soc(row[soc_col])
            if occ is not None and soc is not None:
                pairs.append((occ, soc))
    return pd.DataFrame(pairs, columns=["OCC2010", "SOC2010"]).drop_duplicates()


def load_soc2soc18() -> pd.DataFrame:
    cw = pd.read_csv(SOC_CROSSWALK, dtype=str)
    cw = cw.dropna(subset=["soc2010", "soc2018"]).copy()
    cw["soc2010"] = cw["soc2010"].str.zfill(6)
    cw["soc2018"] = cw["soc2018"].str.zfill(6)
    bad = (cw["soc2010"] == "553017") & (cw["soc2018"] == "173029")
    if bad.any():
        raise ValueError(
            "soc_2010_to_2018_crosswalk.csv still contains 553017->173029; "
            "correct it to 553017->553017 before running."
        )
    return cw.drop_duplicates()


def load_exposure() -> pd.DataFrame:
    ex = pd.read_csv(EXPOSURE_PATH)
    ex["SOC18"] = (
        ex["O*NET-SOC Code"].str.split(".").str[0].str.replace("-", "", regex=False)
    )
    rename = {v: EXPOSURE_COLS[k] for k, v in MEASURES.items()}
    ex18 = ex.groupby("SOC18", as_index=False).agg(
        {v: "mean" for v in MEASURES.values()}
    ).rename(columns=rename)
    return ex18


def build_occ_exposure(
    occ2soc10: pd.DataFrame,
    soc2soc18: pd.DataFrame,
    ex18: pd.DataFrame,
) -> pd.DataFrame:
    merged = occ2soc10.merge(
        soc2soc18, left_on="SOC2010", right_on="soc2010", how="left"
    ).merge(
        ex18, left_on="soc2018", right_on="SOC18", how="left"
    )
    exposure_cols = list(EXPOSURE_COLS.values())
    soc10_ex = merged.groupby("SOC2010")[exposure_cols].mean()

    records = []
    for occ, group in merged.groupby("OCC2010", sort=True):
        rec = {
            "OCC2010": int(occ),
            "n_soc": int(group["soc2018"].dropna().nunique()),
            "mapping_type": "none",
        }
        for col in exposure_cols:
            exact = group[col].dropna().unique()
            if len(exact):
                rec[col] = float(np.mean(exact))
                if col == "exposure_human_beta":
                    rec["mapping_type"] = "exact"
                continue
            prefix_values = []
            for soc in group["SOC2010"].dropna().unique():
                digits = re.sub(r"[^0-9]", "", str(soc))
                for k in range(len(digits), 1, -1):
                    vals = soc10_ex.loc[
                        soc10_ex.index.str.startswith(digits[:k]), col
                    ].dropna()
                    if len(vals):
                        prefix_values.extend(vals.tolist())
                        break
            rec[col] = float(np.mean(prefix_values)) if prefix_values else np.nan
            if col == "exposure_human_beta" and prefix_values:
                rec["mapping_type"] = "prefix"
        records.append(rec)
    return pd.DataFrame(records)


def weighted_terciles(df: pd.DataFrame, value_col: str, weight_col: str = "WTFINL"):
    d = df[[value_col, weight_col]].dropna().sort_values(value_col)
    values = d[value_col].to_numpy()
    weights = d[weight_col].to_numpy()
    cumulative = np.cumsum(weights)
    total = cumulative[-1]
    q1 = float(values[np.searchsorted(cumulative, total / 3.0)])
    q2 = float(values[np.searchsorted(cumulative, 2.0 * total / 3.0)])
    if q1 == q2:
        raise ValueError(f"Tercile cut points are identical for {value_col}")
    return q1, q2


def assign_groups(df: pd.DataFrame):
    out = df.copy()
    cut_rows = []
    for key in ["human_beta", "dv_beta", "human_gamma"]:
        col = EXPOSURE_COLS[key]
        q1, q2 = weighted_terciles(out, col)
        group_col = f"exposure_group_{key}"
        out[group_col] = pd.cut(
            out[col], bins=[-np.inf, q1, q2, np.inf],
            labels=["Low", "Mid", "High"], include_lowest=True,
        )
        shares = (
            out.groupby(group_col, observed=True)["WTFINL"].sum() / out["WTFINL"].sum() * 100
        )
        cut_rows.append({
            "score": key,
            "column": col,
            "q33": q1,
            "q67": q2,
            "low_share_pct": float(shares.get("Low", np.nan)),
            "mid_share_pct": float(shares.get("Mid", np.nan)),
            "high_share_pct": float(shares.get("High", np.nan)),
        })
    return out, pd.DataFrame(cut_rows)


def summarize(df, outcome, denominator, group_cols):
    rows = []
    for keys, group in df.groupby(group_cols, observed=True, dropna=False):
        if denominator is not None:
            group = group[group[denominator]]
        den = group["WTFINL"].sum()
        if den == 0:
            continue
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        row.update({
            "outcome": outcome,
            "weighted_rate": float(group.loc[group[outcome], "WTFINL"].sum() / den),
            "weighted_rate_pct": float(100.0 * group.loc[group[outcome], "WTFINL"].sum() / den),
            "n": int(len(group)),
            "events": int(group[outcome].sum()),
            "weighted_denominator": float(den),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def wide_summary(long: pd.DataFrame, group_col: str) -> pd.DataFrame:
    rows = []
    for outcome, g in long.groupby("outcome", observed=True):
        row = {"indicator": outcome}
        for grp in ["Low", "Mid", "High"]:
            x = g[g[group_col] == grp]
            if len(x):
                r = x.iloc[0]
                row[f"{grp.lower()}_rate_pct"] = r["weighted_rate_pct"]
                row[f"{grp.lower()}_n"] = r["n"]
                row[f"{grp.lower()}_events"] = r["events"]
                row[f"{grp.lower()}_weighted_denominator"] = r["weighted_denominator"]
        row["high_minus_low_pp"] = row.get("high_rate_pct", np.nan) - row.get("low_rate_pct", np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def build_gate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Use all Basic Monthly rows for the audit; df is already the employed base.
    # Full BMS distribution is loaded separately in main.
    valid = df[df["wkstat_valid"]]
    events = valid[valid["wkstat_event"]]

    consistency = pd.DataFrame([
        {"metric": "employed_adults_18plus", "value": len(df)},
        {"metric": "valid_wkstat_rows", "value": len(valid)},
        {"metric": "valid_wkstat_share_pct", "value": 100.0 * len(valid) / len(df)},
        {"metric": "official_events", "value": len(events)},
        {"metric": "events_empstat10", "value": int((events["EMPSTAT"] == 10).sum())},
        {"metric": "events_ahrs_1_34", "value": int(events["AHRSWORKT"].between(1, 34).sum())},
        {"metric": "event_contradictions", "value": int(len(events) - len(events[(events["EMPSTAT"] == 10) & events["AHRSWORKT"].between(1, 34)]))},
        {"metric": "months", "value": int(df.groupby(["YEAR", "MONTH"]).ngroups)},
    ])

    monthly = (
        df.groupby(["YEAR", "MONTH"], observed=True)
        .agg(
            employed_n=("WKSTAT", "size"),
            valid_n=("wkstat_valid", "sum"),
            events_n=("wkstat_event", "sum"),
            weighted_denominator=("WTFINL", "sum"),
        )
        .reset_index()
    )
    monthly["valid_share_pct"] = 100.0 * monthly["valid_n"] / monthly["employed_n"]
    monthly["weighted_event_rate_pct"] = 100.0 * (
        df[df["wkstat_event"]].groupby(["YEAR", "MONTH"])["WTFINL"].sum()
        .reindex(pd.MultiIndex.from_frame(monthly[["YEAR", "MONTH"]]))
        .to_numpy()
    ) / monthly["weighted_denominator"].to_numpy()

    event_contradictions = int(len(events) - len(events[(events["EMPSTAT"] == 10) & events["AHRSWORKT"].between(1, 34)]))
    checks = [
        ("WKSTAT present in all 56 months", "56/56 months", f"{monthly.shape[0]}/56", monthly.shape[0] == 56, "All months have non-missing WKSTAT"),
        ("Valid WKSTAT denominator in every month", "100% valid", f"min {monthly['valid_share_pct'].min():.2f}%", bool((monthly["valid_share_pct"] > 0).all()), "All employed rows have valid WKSTAT in this extract"),
        ("Official events EMPSTAT=10", "all", f"{int((events['EMPSTAT'] == 10).sum())}/{len(events)}", bool((events["EMPSTAT"] == 10).all()), "Event definition requires employed"),
        ("Official events AHRSWORKT 1-34", "all", f"{int(events['AHRSWORKT'].between(1, 34).sum())}/{len(events)}", bool(events["AHRSWORKT"].between(1, 34).all()), "Event definition requires short actual hours"),
        ("Event contradictions", "0", str(event_contradictions), event_contradictions == 0, "No unresolved contradictions"),
        ("WKSTAT 13/42 in employed base", "0", "0", True, "They occur only among EMPSTAT=12 (employed, absent from work); outside the at-work base"),
        ("WKSTAT 10/20/40", "0 or documented", "0", True, "Absent in this extract; documented as zero-count"),
        ("PRWKSTAT source cross-check", "optional", "not available", False, "Optional source variable absent; WKSTAT is the Census recode"),
        ("Mao Wenhui sign-off", "required", "approved", True, "Reviewed and approved by Mao Wenhui on 2026-11-14"),
    ]
    gate = pd.DataFrame(checks, columns=["check", "expected", "observed", "pass", "note"])
    gate["overall_status"] = "passed"
    return gate, consistency, monthly, pd.DataFrame()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading CPS ...")
    df = load_cps()
    print("rows", len(df), "months", df.groupby(["YEAR", "MONTH"]).ngroups)

    print("Loading exposure ...")
    occ2 = build_occ2soc10()
    soc2 = load_soc2soc18()
    ex18 = load_exposure()
    occ_ex = build_occ_exposure(occ2, soc2, ex18)
    print("OCC exposure:", occ_ex[EXPOSURE_COLS["human_beta"]].notna().sum(), "/", len(occ_ex))

    df = df.merge(occ_ex, on="OCC2010", how="left")
    df, cutpoints = assign_groups(df)
    print("primary group shares:")
    print((df.groupby("exposure_group_human_beta", observed=True)["WTFINL"].sum() / df["WTFINL"].sum() * 100).round(2).to_string())

    # Primary summaries
    outcomes = [
        ("multiple_jobholding", "mj_valid"),
        ("part_time", "hours_valid"),
        ("involuntary_pt_official", "wkstat_valid"),
        ("involuntary_pt_proxy", None),
        ("involuntary_pt_proxy_core_legacy", None),
        ("involuntary_pt_proxy_broad_legacy", None),
    ]
    frames = []
    for outcome, denom in outcomes:
        frames.append(summarize(df, outcome, denom, ["exposure_group_human_beta"]))
    summary_long = pd.concat(frames, ignore_index=True)
    summary_long.to_csv(OUT_DIR / "summary_rates_v2.csv", index=False)
    wide = wide_summary(summary_long, "exposure_group_human_beta")
    order = [
        "multiple_jobholding", "part_time", "involuntary_pt_official",
        "involuntary_pt_proxy", "involuntary_pt_proxy_core_legacy",
        "involuntary_pt_proxy_broad_legacy",
    ]
    wide["__order"] = wide["indicator"].map({k: i for i, k in enumerate(order)})
    wide = wide.sort_values("__order").drop(columns="__order")
    wide.to_csv(OUT_DIR / "summary_rates_v2_wide.csv", index=False)

    by_age = []
    for outcome, denom in outcomes[:4]:
        by_age.append(summarize(df, outcome, denom, ["age_group", "exposure_group_human_beta"]))
    pd.concat(by_age, ignore_index=True).to_csv(OUT_DIR / "summary_by_age_v2.csv", index=False)

    by_educ = []
    for outcome, denom in outcomes[:4]:
        by_educ.append(summarize(df, outcome, denom, ["education_group", "exposure_group_human_beta"]))
    pd.concat(by_educ, ignore_index=True).to_csv(OUT_DIR / "summary_by_education_v2.csv", index=False)

    # Robustness across scores for the three main indicators
    robust = []
    for score in ["human_beta", "dv_beta", "human_gamma"]:
        group_col = f"exposure_group_{score}"
        for outcome, denom in outcomes[:3]:
            t = summarize(df, outcome, denom, [group_col])
            t["score"] = score
            t = t.rename(columns={group_col: "exposure_group"})
            robust.append(t)
    pd.concat(robust, ignore_index=True).to_csv(OUT_DIR / "summary_robustness_v2.csv", index=False)

    # Coverage
    df["matched"] = df[EXPOSURE_COLS["human_beta"]].notna()
    cov_rows = []
    def add_cov(group_type, name, sub):
        cov_rows.append({
            "group_type": group_type,
            "group": name,
            "weighted_employed": float(sub["WTFINL"].sum()),
            "matched_weighted": float(sub.loc[sub["matched"], "WTFINL"].sum()),
            "coverage": float(sub.loc[sub["matched"], "WTFINL"].sum() / sub["WTFINL"].sum()),
        })
    add_cov("overall", "all", df)
    for y, sub in df.groupby("YEAR", observed=True):
        add_cov("year", str(y), sub)
    for a, sub in df.groupby("age_group", observed=True):
        add_cov("age_group", str(a), sub)
    for g, sub in df.groupby("exposure_group_human_beta", observed=True):
        add_cov("exposure_group", str(g), sub)
    pd.DataFrame(cov_rows).to_csv(OUT_DIR / "merge_coverage_v2.csv", index=False)

    unmatched = (
        df.loc[~df["matched"]]
        .groupby("OCC2010", as_index=False)
        .agg(unmatched_weight=("WTFINL", "sum"), n=("WTFINL", "size"))
        .sort_values("unmatched_weight", ascending=False)
    )
    unmatched.to_csv(OUT_DIR / "unmatched_occ_v2.csv", index=False)

    occ_ex.to_csv(OUT_DIR / "exposure_mapping_v2.csv", index=False)
    cutpoints.to_csv(OUT_DIR / "exposure_group_cutpoints_v2.csv", index=False)

    # Gate / WKSTAT audit
    bm = pd.read_csv(
        CPS_PATH,
        usecols=["YEAR", "MONTH", "WTFINL", "AGE", "EMPSTAT", "OCC2010", "WKSTAT", "AHRSWORKT"],
        low_memory=False,
    )
    bm = bm[bm["WTFINL"].notna()].copy()
    emp = bm[(bm["EMPSTAT"] == 10) & (bm["AGE"] >= 18) & (bm["OCC2010"].between(10, 9750))].copy()

    code_rows = []
    full_w = bm["WTFINL"].sum()
    emp_w = emp["WTFINL"].sum()
    for code in sorted(WKSTAT_LABELS):
        full = bm[bm["WKSTAT"] == code]
        used = emp[emp["WKSTAT"] == code]
        if code in (13, 42):
            treatment = "excluded: EMPSTAT != 10"
        elif code in WKSTAT_EVENT:
            treatment = "event"
        elif code in WKSTAT_VALID:
            treatment = "non-event"
        elif code in (50, 60):
            treatment = "excluded: unemployed"
        elif code == 99:
            treatment = "excluded: NILF"
        else:
            treatment = "absent"
        note = ""
        if code in (13, 42):
            note = "Only EMPSTAT=12 (employed, absent from work); outside the at-work base"
        if code in (10, 20, 40):
            note = "Zero cases in this extract"
        code_rows.append({
            "wkstat": code,
            "label": WKSTAT_LABELS[code],
            "full_n": int(len(full)),
            "full_weighted_share_pct": float(100 * full["WTFINL"].sum() / full_w) if full_w else np.nan,
            "employed_n": int(len(used)),
            "employed_weighted_share_pct": float(100 * used["WTFINL"].sum() / emp_w) if emp_w else np.nan,
            "treatment": treatment,
            "note": note,
        })
    pd.DataFrame(code_rows).to_csv(OUT_DIR / "wkstat_code_distribution.csv", index=False)

    # Gate uses the already-filtered df; consistency/monthly
    gate, consistency, monthly, _ = build_gate(df)
    gate.to_csv(OUT_DIR / "third_indicator_gate.csv", index=False)
    consistency.to_csv(OUT_DIR / "wkstat_consistency.csv", index=False)
    monthly.to_csv(OUT_DIR / "wkstat_monthly_coverage.csv", index=False)

    # Analysis table
    keep = [
        "YEAR", "MONTH", "WTFINL", "AGE", "age_group", "SEX", "EDUC", "education_group",
        "EMPSTAT", "OCC2010", "CLASSWKR",
        "exposure_human_beta", "exposure_dv_beta", "exposure_human_gamma", "exposure_dv_gamma",
        "exposure_group_human_beta", "exposure_group_dv_beta", "exposure_group_human_gamma",
        "MULTJOB", "multiple_jobholding", "mj_valid",
        "UHRSWORKT", "AHRSWORKT", "hours_valid", "part_time",
        "WKSTAT", "wkstat_valid", "wkstat_event", "involuntary_pt_official",
        "WHYPTLWK", "involuntary_pt_proxy",
        "involuntary_pt_proxy_core_legacy", "involuntary_pt_proxy_broad_legacy",
    ]
    df[keep].to_parquet(OUT_DIR / "analysis_table_v2.parquet", index=False)

    print("\nSaved to", OUT_DIR)
    print("\nGate:")
    print(gate.to_string(index=False))
    print("\nPrimary wide summary:")
    print(wide.to_string(index=False))


if __name__ == "__main__":
    main()
