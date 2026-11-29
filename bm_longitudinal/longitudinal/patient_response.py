#!/usr/bin/env python3
"""Patient-level response from the lesion-level response tables.

For each patient and follow-up exam:

* local response: total enhancing tumour volume (TETV) of the baseline lesions
  at follow-up vs baseline (relative change, log rate per month);
* intracranial burden: follow-up TETV of the baseline lesions plus the volume
  of new lesions, vs baseline TETV. Burden category: increased (>= +20%),
  decreased (<= -30%), otherwise stable;
* new-lesion event, disappeared/enlarged/decreased lesion counts and
  mixed-response flags.

Exams whose baseline mask is empty but that have new lesions at follow-up get
a row with baseline TETV = 0 and burden category "increased".

Inputs: ``<prefix>_baseline_lesion_response.csv`` and ``<prefix>_new_lesions.csv``
from ``lesion_response``.
Outputs: ``<prefix>.csv`` and ``<prefix>_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    # keep patient ids as strings (ids such as "001" must not become integers)
    return pd.read_csv(path, dtype={"patient": str})


def split_ids(raw: object) -> List[str]:
    if raw is None or pd.isna(raw):
        return []
    value = str(raw).strip()
    if not value:
        return []
    return [item for item in value.split(";") if item]


def safe_percent_change(post_value: float, pre_value: float) -> float:
    if pre_value <= 0 or pd.isna(pre_value) or pd.isna(post_value):
        return np.nan
    return (post_value - pre_value) / pre_value * 100.0


def safe_log_rate(post_value: float, pre_value: float, delta_months: float) -> float:
    if pre_value <= 0 or post_value <= 0 or delta_months <= 0:
        return np.nan
    return float(math.log(post_value / pre_value) / delta_months)


def safe_log_rate_epsilon(post_value: float, pre_value: float, delta_months: float, epsilon: float) -> float:
    if pre_value <= 0 or delta_months <= 0:
        return np.nan
    return float(math.log((post_value + epsilon) / (pre_value + epsilon)) / delta_months)


def bool_sum(series: pd.Series) -> int:
    if series.empty:
        return 0
    return int(series.fillna(False).astype(bool).sum())


def aggregate_new_lesions(new_df: pd.DataFrame) -> pd.DataFrame:
    if new_df.empty:
        return pd.DataFrame(
            columns=[
                "patient",
                "followup_time_index",
                "new_lesion_count",
                "new_lesion_volume_mm3",
                "new_lesion_volume_ml",
                "small_new_lesion_count",
                "largest_new_lesion_diameter_3d_mm",
            ]
        )
    grouped = new_df.groupby(["patient", "followup_time_index"], dropna=False).agg(
        new_lesion_count=("new_lesion_id", "count"),
        new_lesion_volume_mm3=("volume_mm3", "sum"),
        small_new_lesion_count=("small_lesion", "sum"),
        largest_new_lesion_diameter_3d_mm=("longest_diameter_3d_mm", "max"),
    ).reset_index()
    grouped["new_lesion_volume_ml"] = grouped["new_lesion_volume_mm3"] / 1000.0
    return grouped


def compute_patient_response_base(response_df: pd.DataFrame, new_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Patient rows for follow-up exams with at least one baseline lesion."""
    if response_df.empty:
        return pd.DataFrame()

    new_summary = aggregate_new_lesions(new_df)
    rows: List[Dict[str, object]] = []
    for (patient, followup_time), group in response_df.groupby(["patient", "followup_time_index"], dropna=False):
        group = group.copy()
        baseline_time = int(group["baseline_time_index"].iloc[0])
        followup_time = int(followup_time)
        delta_months = float(group["delta_t_months"].iloc[0])
        delta_days = float(group["delta_t_days"].iloc[0])

        baseline_tetv = float(group["baseline_volume_mm3"].sum())
        post_existing_tetv = float(group["post_rt_volume_for_response_mm3"].sum())
        local_abs_change = post_existing_tetv - baseline_tetv
        local_rel_change = safe_percent_change(post_existing_tetv, baseline_tetv)
        local_log_rate = safe_log_rate(post_existing_tetv, baseline_tetv, delta_months)
        local_log_rate_eps = safe_log_rate_epsilon(post_existing_tetv, baseline_tetv, delta_months, args.log_epsilon_mm3)

        new_row = new_summary[
            (new_summary["patient"] == patient)
            & (new_summary["followup_time_index"].astype(int) == followup_time)
        ]
        if new_row.empty:
            new_count = 0
            new_volume = 0.0
            small_new_count = 0
            largest_new_diameter = np.nan
        else:
            first_new = new_row.iloc[0]
            new_count = int(first_new["new_lesion_count"])
            new_volume = float(first_new["new_lesion_volume_mm3"])
            small_new_count = int(first_new["small_new_lesion_count"])
            largest_new_diameter = float(first_new["largest_new_lesion_diameter_3d_mm"])

        post_total_tetv = post_existing_tetv + new_volume
        intracranial_abs_change = post_total_tetv - baseline_tetv
        intracranial_rel_change = safe_percent_change(post_total_tetv, baseline_tetv)
        intracranial_log_rate = safe_log_rate(post_total_tetv, baseline_tetv, delta_months)
        intracranial_log_rate_eps = safe_log_rate_epsilon(post_total_tetv, baseline_tetv, delta_months, args.log_epsilon_mm3)

        matched_post_ids = set()
        for raw_ids in group["matched_post_lesion_ids"]:
            matched_post_ids.update(split_ids(raw_ids))

        lesion_count_baseline = int(len(group))
        disappeared_count = bool_sum(group["disappeared_lesion"])
        enlarged_count = bool_sum(group["enlarged_lesion"])
        volume_increased_count = bool_sum(group["volume_increased_any"])
        small_baseline_count = bool_sum(group["small_lesion"])
        small_lt5_count = bool_sum(group["small_lesion_lt5mm"]) if "small_lesion_lt5mm" in group else 0
        small_lt10_count = bool_sum(group["small_lesion_lt10mm"]) if "small_lesion_lt10mm" in group else small_baseline_count

        decreased_count = int((group["relative_volume_change_percent"] <= -abs(args.decreased_relative_threshold_percent)).sum())
        any_shrinking = bool((group["relative_volume_change_percent"] < 0).any())
        any_decreased = bool(decreased_count > 0)
        any_enlarged_or_new = bool(enlarged_count > 0 or new_count > 0)
        mixed_response = bool(any_shrinking and any_enlarged_or_new)
        mixed_response_strict = bool(any_decreased and any_enlarged_or_new)

        small_group = group[group["small_lesion"].fillna(False).astype(bool)]
        if small_group.empty:
            small_tetv_pre = 0.0
            small_tetv_post = 0.0
            small_rel_change = np.nan
            small_disappeared_count = 0
            small_enlarged_count = 0
        else:
            small_tetv_pre = float(small_group["baseline_volume_mm3"].sum())
            small_tetv_post = float(small_group["post_rt_volume_for_response_mm3"].sum())
            small_rel_change = safe_percent_change(small_tetv_post, small_tetv_pre)
            small_disappeared_count = bool_sum(small_group["disappeared_lesion"])
            small_enlarged_count = bool_sum(small_group["enlarged_lesion"])

        volume_weighted_response = local_rel_change
        burden_category = "decreased"
        if pd.isna(intracranial_rel_change):
            burden_category = "not_evaluable"
        elif intracranial_rel_change >= args.intracranial_progression_threshold_percent:
            burden_category = "increased"
        elif intracranial_rel_change > -abs(args.decreased_relative_threshold_percent):
            burden_category = "stable"

        rows.append(
            {
                "patient": patient,
                "baseline_time_index": baseline_time,
                "followup_time_index": followup_time,
                "baseline_date": group["baseline_date"].iloc[0],
                "followup_date": group["followup_date"].iloc[0],
                "delta_t_days": delta_days,
                "delta_t_months": delta_months,
                "baseline_tetv_mm3": baseline_tetv,
                "baseline_tetv_ml": baseline_tetv / 1000.0,
                "post_existing_tetv_mm3": post_existing_tetv,
                "post_existing_tetv_ml": post_existing_tetv / 1000.0,
                "post_total_tetv_with_new_mm3": post_total_tetv,
                "post_total_tetv_with_new_ml": post_total_tetv / 1000.0,
                "local_absolute_tetv_change_mm3": local_abs_change,
                "local_relative_tetv_change_percent": local_rel_change,
                "local_log_tetv_change_rate_per_month": local_log_rate,
                "local_log_tetv_change_rate_epsilon_per_month": local_log_rate_eps,
                "intracranial_absolute_burden_change_mm3": intracranial_abs_change,
                "intracranial_burden_change_percent": intracranial_rel_change,
                "intracranial_log_burden_change_rate_per_month": intracranial_log_rate,
                "intracranial_log_burden_change_rate_epsilon_per_month": intracranial_log_rate_eps,
                "volume_weighted_response_percent": volume_weighted_response,
                "mean_lesion_relative_change_percent": float(group["relative_volume_change_percent"].mean()),
                "median_lesion_relative_change_percent": float(group["relative_volume_change_percent"].median()),
                "lesion_count_baseline": lesion_count_baseline,
                "lesion_count_post_existing_matched_components": int(len(matched_post_ids)),
                "lesion_count_post_total_components": int(len(matched_post_ids) + new_count),
                "new_lesion_count": new_count,
                "new_lesion_volume_mm3": new_volume,
                "new_lesion_volume_ml": new_volume / 1000.0,
                "small_new_lesion_count": small_new_count,
                "largest_new_lesion_diameter_3d_mm": largest_new_diameter,
                "intracranial_new_lesion_event": bool(new_count > 0),
                "distant_brain_failure_candidate": bool(new_count > 0),
                "disappeared_lesion_count": disappeared_count,
                "enlarged_lesion_count": enlarged_count,
                "volume_increased_lesion_count": volume_increased_count,
                "decreased_lesion_count": decreased_count,
                "small_baseline_lesion_count": small_baseline_count,
                "small_lt5mm_baseline_lesion_count": small_lt5_count,
                "small_lt10mm_baseline_lesion_count": small_lt10_count,
                "small_baseline_tetv_mm3": small_tetv_pre,
                "small_post_existing_tetv_mm3": small_tetv_post,
                "small_relative_tetv_change_percent": small_rel_change,
                "small_disappeared_lesion_count": small_disappeared_count,
                "small_enlarged_lesion_count": small_enlarged_count,
                "any_shrinking_baseline_lesion": any_shrinking,
                "any_decreased_baseline_lesion": any_decreased,
                "any_enlarged_or_new_lesion": any_enlarged_or_new,
                "mixed_response": mixed_response,
                "mixed_response_strict": mixed_response_strict,
                "intracranial_burden_category": burden_category,
            }
        )
    return pd.DataFrame(rows)


def compute_patient_response(response_df: pd.DataFrame, new_df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Base rows plus rows for exams with an empty baseline mask and new lesions."""
    patient_df = compute_patient_response_base(response_df, new_df, args) if not response_df.empty else pd.DataFrame()
    if new_df.empty:
        return patient_df

    new_summary = aggregate_new_lesions(new_df)
    if new_summary.empty:
        return patient_df

    existing = set()
    if not patient_df.empty:
        existing = set(zip(patient_df["patient"].astype(str), patient_df["followup_time_index"].astype(int)))

    metadata_cols = [
        "patient",
        "baseline_time_index",
        "followup_time_index",
        "baseline_date",
        "followup_date",
        "delta_t_days",
        "delta_t_months",
    ]
    meta = new_df[metadata_cols].drop_duplicates(["patient", "followup_time_index"])
    new_summary = new_summary.merge(meta, on=["patient", "followup_time_index"], how="left")

    rows = []
    for _, row in new_summary.iterrows():
        patient = str(row["patient"])
        followup_time = int(row["followup_time_index"])
        if (patient, followup_time) in existing:
            continue

        new_count = int(row["new_lesion_count"])
        new_volume = float(row["new_lesion_volume_mm3"])
        rows.append(
            {
                "patient": patient,
                "baseline_time_index": int(row["baseline_time_index"]),
                "followup_time_index": followup_time,
                "baseline_date": row.get("baseline_date"),
                "followup_date": row.get("followup_date"),
                "delta_t_days": float(row.get("delta_t_days", np.nan)),
                "delta_t_months": float(row.get("delta_t_months", np.nan)),
                "baseline_tetv_mm3": 0.0,
                "baseline_tetv_ml": 0.0,
                "post_existing_tetv_mm3": 0.0,
                "post_existing_tetv_ml": 0.0,
                "post_total_tetv_with_new_mm3": new_volume,
                "post_total_tetv_with_new_ml": new_volume / 1000.0,
                "local_absolute_tetv_change_mm3": 0.0,
                "local_relative_tetv_change_percent": np.nan,
                "local_log_tetv_change_rate_per_month": np.nan,
                "local_log_tetv_change_rate_epsilon_per_month": np.nan,
                "intracranial_absolute_burden_change_mm3": new_volume,
                "intracranial_burden_change_percent": np.nan,
                "intracranial_log_burden_change_rate_per_month": np.nan,
                "intracranial_log_burden_change_rate_epsilon_per_month": np.nan,
                "volume_weighted_response_percent": np.nan,
                "mean_lesion_relative_change_percent": np.nan,
                "median_lesion_relative_change_percent": np.nan,
                "lesion_count_baseline": 0,
                "lesion_count_post_existing_matched_components": 0,
                "lesion_count_post_total_components": new_count,
                "new_lesion_count": new_count,
                "new_lesion_volume_mm3": new_volume,
                "new_lesion_volume_ml": new_volume / 1000.0,
                "small_new_lesion_count": int(row["small_new_lesion_count"]),
                "largest_new_lesion_diameter_3d_mm": float(row["largest_new_lesion_diameter_3d_mm"]),
                "intracranial_new_lesion_event": bool(new_count > 0),
                "distant_brain_failure_candidate": bool(new_count > 0),
                "disappeared_lesion_count": 0,
                "enlarged_lesion_count": 0,
                "volume_increased_lesion_count": 0,
                "decreased_lesion_count": 0,
                "small_baseline_lesion_count": 0,
                "small_lt5mm_baseline_lesion_count": 0,
                "small_lt10mm_baseline_lesion_count": 0,
                "small_baseline_tetv_mm3": 0.0,
                "small_post_existing_tetv_mm3": 0.0,
                "small_relative_tetv_change_percent": np.nan,
                "small_disappeared_lesion_count": 0,
                "small_enlarged_lesion_count": 0,
                "any_shrinking_baseline_lesion": False,
                "any_decreased_baseline_lesion": False,
                "any_enlarged_or_new_lesion": bool(new_count > 0),
                "mixed_response": False,
                "mixed_response_strict": False,
                "intracranial_burden_category": "increased" if new_count > 0 else "stable",
            }
        )

    if not rows:
        return patient_df
    extra_df = pd.DataFrame(rows)
    if patient_df.empty:
        return extra_df
    return pd.concat([patient_df, extra_df], ignore_index=True).sort_values(["patient", "followup_time_index"]).reset_index(drop=True)


def write_outputs(patient_df: pd.DataFrame, output_dir: Path, output_prefix: str, args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    patient_csv = output_dir / f"{output_prefix}.csv"
    summary_json = output_dir / f"{output_prefix}_summary.json"

    patient_df.to_csv(patient_csv, index=False)

    unique_patients = int(patient_df["patient"].nunique()) if not patient_df.empty else 0
    new_event_df = patient_df[patient_df["intracranial_new_lesion_event"].fillna(False).astype(bool)] if not patient_df.empty else patient_df
    mixed_df = patient_df[patient_df["mixed_response"].fillna(False).astype(bool)] if not patient_df.empty else patient_df
    mixed_strict_df = patient_df[patient_df["mixed_response_strict"].fillna(False).astype(bool)] if not patient_df.empty else patient_df
    summary = {
        "created_at": datetime.now().isoformat(),
        "baseline_response_table": str(args.baseline_response_table),
        "new_lesions_table": str(args.new_lesions_table),
        "output_dir": str(output_dir),
        "outputs": {
            "patient_response_csv": str(patient_csv),
            "summary_json": str(summary_json),
        },
        "patients": unique_patients,
        "patient_followup_comparisons": int(len(patient_df)),
        "new_lesion_event_comparisons": int(patient_df["intracranial_new_lesion_event"].sum()) if not patient_df.empty else 0,
        "new_lesion_event_patients": int(new_event_df["patient"].nunique()) if not patient_df.empty else 0,
        "mixed_response_comparisons": int(patient_df["mixed_response"].sum()) if not patient_df.empty else 0,
        "mixed_response_patients": int(mixed_df["patient"].nunique()) if not patient_df.empty else 0,
        "mixed_response_strict_comparisons": int(patient_df["mixed_response_strict"].sum()) if not patient_df.empty else 0,
        "mixed_response_strict_patients": int(mixed_strict_df["patient"].nunique()) if not patient_df.empty else 0,
        "total_new_lesions": int(patient_df["new_lesion_count"].sum()) if not patient_df.empty else 0,
        "total_disappeared_lesions": int(patient_df["disappeared_lesion_count"].sum()) if not patient_df.empty else 0,
        "median_local_relative_tetv_change_percent": float(patient_df["local_relative_tetv_change_percent"].median()) if not patient_df.empty else None,
        "median_intracranial_burden_change_percent": float(patient_df["intracranial_burden_change_percent"].median()) if not patient_df.empty else None,
        "parameters": {
            "decreased_relative_threshold_percent": args.decreased_relative_threshold_percent,
            "intracranial_progression_threshold_percent": args.intracranial_progression_threshold_percent,
            "log_epsilon_mm3": args.log_epsilon_mm3,
        },
    }
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline-response-table", required=True, help="<prefix>_baseline_lesion_response.csv from lesion_response")
    parser.add_argument("--new-lesions-table", required=True, help="<prefix>_new_lesions.csv from lesion_response")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--output-prefix", default="prediction_patient_response", help="Output file prefix")
    parser.add_argument("--decreased-relative-threshold-percent", type=float, default=30.0, help="Threshold for decreased baseline lesion")
    parser.add_argument("--intracranial-progression-threshold-percent", type=float, default=20.0, help="Threshold for increased intracranial burden")
    parser.add_argument("--log-epsilon-mm3", type=float, default=0.25, help="Pseudovolume for epsilon log-rate")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.baseline_response_table = Path(args.baseline_response_table)
    args.new_lesions_table = Path(args.new_lesions_table)
    args.output_dir = Path(args.output_dir)

    response_df = read_table(args.baseline_response_table)
    new_df = read_table(args.new_lesions_table) if args.new_lesions_table.is_file() else pd.DataFrame()
    if response_df.empty and new_df.empty:
        raise ValueError(f"Baseline response table is empty: {args.baseline_response_table}")
    patient_df = compute_patient_response(response_df, new_df, args)
    write_outputs(patient_df, args.output_dir, args.output_prefix, args)
    print(
        "Done. "
        f"patients={patient_df['patient'].nunique() if not patient_df.empty else 0} "
        f"comparisons={len(patient_df)} "
        f"new_event_comparisons={int(patient_df['intracranial_new_lesion_event'].sum()) if not patient_df.empty else 0} "
        f"mixed_response_comparisons={int(patient_df['mixed_response'].sum()) if not patient_df.empty else 0} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
