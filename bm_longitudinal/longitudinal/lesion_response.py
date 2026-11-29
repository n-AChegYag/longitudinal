#!/usr/bin/env python3
"""Lesion-level response from the longitudinal lesion graph.

For every baseline lesion and follow-up exam:

* post-treatment volume = summed volume of matched follow-up components; when
  one follow-up component is matched by several baseline lesions (merge), its
  volume is shared in proportion to the baseline volumes;
* relative volume change, volume ratio and log volume-change rate per month
  (interval from ``date`` in the per-exam metadata JSON, 30.4375 days/month);
* category: disappeared (no match), enlarged (> +20%), decreased (<= -30%),
  otherwise stable;
* small-lesion flags by baseline longest 3D diameter (< 5 mm, < 10 mm).

Follow-up lesions without a baseline match are listed as new lesions. When
the baseline mask is empty, every follow-up lesion is new. When a follow-up
mask is empty, every baseline lesion is disappeared.

Inputs: lesion/timepoint tables (``extract_lesion_metrics``), edge/status
tables (``match_lesions``) and the registered directory holding the per-exam
metadata JSON files.
Outputs: ``<prefix>_baseline_lesion_response.csv``, ``<prefix>_new_lesions.csv``,
``<prefix>_patient_summary.csv`` and ``<prefix>_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    # keep patient ids as strings (ids such as "001" must not become integers)
    return pd.read_csv(path, dtype={"patient": str})


def parse_date(value: object) -> Optional[pd.Timestamp]:
    if value is None or pd.isna(value):
        return None
    try:
        return pd.to_datetime(str(value)).normalize()
    except Exception:
        return None


def read_registered_metadata(registered_dir: Path, patient: str, time_index: int) -> Dict[str, object]:
    path = registered_dir / patient / f"{patient}_{int(time_index)}_to_time0.json"
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def metadata_date_map(registered_dir: Path, cases: Sequence[Tuple[str, int]]) -> Dict[Tuple[str, int], Dict[str, object]]:
    mapping: Dict[Tuple[str, int], Dict[str, object]] = {}
    for patient, time_index in sorted(set((str(patient), int(time_index)) for patient, time_index in cases)):
        metadata = read_registered_metadata(registered_dir, patient, time_index)
        date_value = parse_date(metadata.get("date"))
        mapping[(patient, time_index)] = {
            "study_id": metadata.get("study_id"),
            "date": date_value,
            "date_string": date_value.date().isoformat() if date_value is not None else None,
            "time": metadata.get("time"),
        }
    return mapping


def interval_months(
    baseline_date: Optional[pd.Timestamp],
    followup_date: Optional[pd.Timestamp],
    days_per_month: float,
) -> Tuple[float, float]:
    if baseline_date is None or followup_date is None:
        return np.nan, np.nan
    delta_days = float((followup_date - baseline_date).days)
    return delta_days, delta_days / days_per_month if days_per_month > 0 else np.nan


def split_ids(raw: object) -> List[str]:
    if raw is None or pd.isna(raw):
        return []
    value = str(raw).strip()
    if not value:
        return []
    return [item for item in value.split(";") if item]


def response_category(
    relative_change_percent: float,
    disappeared: bool,
    enlarged: bool,
    shrinkage_threshold_percent: float,
) -> str:
    if disappeared:
        return "disappeared"
    if pd.isna(relative_change_percent):
        return "not_evaluable"
    if enlarged:
        return "enlarged"
    if relative_change_percent <= -abs(shrinkage_threshold_percent):
        return "decreased"
    return "stable"


def build_post_allocation(edges_df: pd.DataFrame, lesion_df: pd.DataFrame) -> pd.DataFrame:
    if edges_df.empty:
        return pd.DataFrame(columns=["pre_lesion_id", "followup_time_index", "allocated_post_volume_mm3"])

    lesion_volume = lesion_df.set_index("lesion_id")["volume_mm3"].to_dict()
    rows: List[Dict[str, object]] = []
    for (patient, followup_time, post_id), group in edges_df.groupby(["patient", "followup_time_index", "post_lesion_id"]):
        unique_pre_ids = sorted(set(str(item) for item in group["pre_lesion_id"]))
        post_volume = float(lesion_volume.get(post_id, group["post_volume_mm3"].iloc[0]))
        pre_volumes = {pre_id: float(lesion_volume.get(pre_id, np.nan)) for pre_id in unique_pre_ids}
        valid_total = sum(volume for volume in pre_volumes.values() if not pd.isna(volume) and volume > 0)
        for pre_id in unique_pre_ids:
            pre_volume = pre_volumes[pre_id]
            if valid_total > 0 and not pd.isna(pre_volume) and pre_volume > 0:
                allocated = post_volume * pre_volume / valid_total
            else:
                allocated = post_volume / max(len(unique_pre_ids), 1)
            rows.append(
                {
                    "patient": patient,
                    "followup_time_index": int(followup_time),
                    "pre_lesion_id": pre_id,
                    "post_lesion_id": post_id,
                    "post_volume_mm3": post_volume,
                    "post_pre_match_count": len(unique_pre_ids),
                    "allocated_post_volume_mm3": float(allocated),
                }
            )
    return pd.DataFrame(rows)


def add_zero_lesion_followup_statuses(
    lesion_df: pd.DataFrame,
    status_df: pd.DataFrame,
    timepoint_df: pd.DataFrame,
) -> pd.DataFrame:
    if timepoint_df.empty:
        return status_df

    status_df = status_df.copy()
    existing = set()
    if not status_df.empty:
        existing = set(
            (str(row["patient"]), int(row["followup_time_index"]))
            for _, row in status_df.iterrows()
        )

    rows: List[Dict[str, object]] = []
    for patient, patient_tp in timepoint_df.groupby("patient", dropna=False):
        patient = str(patient)
        patient_tp = patient_tp.sort_values("time_index")
        if len(patient_tp) < 2:
            continue
        baseline_time = int(patient_tp.iloc[0]["time_index"])
        baseline_rows = lesion_df[
            (lesion_df["patient"].astype(str) == patient)
            & (lesion_df["time_index"].astype(int) == baseline_time)
        ].copy()
        if baseline_rows.empty:
            continue
        for _, followup in patient_tp.iloc[1:].iterrows():
            followup_time = int(followup["time_index"])
            if (patient, followup_time) in existing:
                continue
            if int(followup.get("kept_lesion_count", 0)) != 0:
                continue
            for _, lesion in baseline_rows.iterrows():
                rows.append(
                    {
                        "patient": patient,
                        "followup_time_index": followup_time,
                        "lesion_role": "baseline",
                        "lesion_id": lesion["lesion_id"],
                        "component_label": int(lesion["component_label"]),
                        "status": "disappeared_complete_radiographic_response",
                        "matched_lesion_ids": "",
                        "volume_mm3": float(lesion["volume_mm3"]),
                        "longest_diameter_3d_mm": lesion.get("longest_diameter_3d_mm"),
                    }
                )
    if not rows:
        return status_df
    return pd.concat([status_df, pd.DataFrame(rows)], ignore_index=True)


def compute_baseline_response_rows(
    lesion_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    status_df: pd.DataFrame,
    metadata: Dict[Tuple[str, int], Dict[str, object]],
    args: argparse.Namespace,
) -> pd.DataFrame:
    lesion_by_id = lesion_df.set_index("lesion_id", drop=False)
    baseline_status = status_df[status_df["lesion_role"] == "baseline"].copy()
    post_allocation = build_post_allocation(edges_df, lesion_df)

    edge_groups = {
        key: group.copy()
        for key, group in edges_df.groupby(["pre_lesion_id", "followup_time_index"])
    } if not edges_df.empty else {}
    alloc_groups = {
        key: group.copy()
        for key, group in post_allocation.groupby(["pre_lesion_id", "followup_time_index"])
    } if not post_allocation.empty else {}

    rows: List[Dict[str, object]] = []
    for _, status in baseline_status.iterrows():
        pre_id = str(status["lesion_id"])
        patient = str(status["patient"])
        followup_time = int(status["followup_time_index"])
        if pre_id not in lesion_by_id.index:
            continue
        pre = lesion_by_id.loc[pre_id]
        baseline_time = int(pre["time_index"])
        baseline_meta = metadata.get((patient, baseline_time), {})
        followup_meta = metadata.get((patient, followup_time), {})
        delta_days, delta_months = interval_months(
            baseline_meta.get("date"),
            followup_meta.get("date"),
            args.days_per_month,
        )

        matched_ids = split_ids(status.get("matched_lesion_ids"))
        edge_key = (pre_id, followup_time)
        edges = edge_groups.get(edge_key, pd.DataFrame())
        alloc = alloc_groups.get(edge_key, pd.DataFrame())
        disappeared = str(status["status"]) == "disappeared_complete_radiographic_response" or len(matched_ids) == 0

        baseline_volume = float(pre["volume_mm3"])
        if disappeared:
            post_volume_sum = 0.0
            post_volume_allocated = 0.0
        else:
            matched_post_ids = sorted(set(matched_ids))
            post_volume_sum = float(
                lesion_by_id.loc[matched_post_ids, "volume_mm3"].sum()
                if matched_post_ids
                else edges["post_volume_mm3"].sum()
            )
            post_volume_allocated = float(alloc["allocated_post_volume_mm3"].sum()) if not alloc.empty else post_volume_sum

        uses_allocation = bool(not alloc.empty and (alloc["post_pre_match_count"] > 1).any())
        post_volume_for_response = post_volume_allocated if args.use_allocated_merge_volume else post_volume_sum
        absolute_change = post_volume_for_response - baseline_volume
        relative_change = absolute_change / baseline_volume * 100.0 if baseline_volume > 0 else np.nan
        volume_ratio = post_volume_for_response / baseline_volume if baseline_volume > 0 else np.nan
        if post_volume_for_response > 0 and baseline_volume > 0:
            log_volume_change = float(math.log(volume_ratio))
            log_rate = log_volume_change / delta_months if delta_months and delta_months > 0 else np.nan
        else:
            log_volume_change = np.nan
            log_rate = np.nan

        epsilon = max(args.log_epsilon_mm3, 0.0)
        if baseline_volume > 0 and delta_months and delta_months > 0:
            log_volume_change_eps = float(math.log((post_volume_for_response + epsilon) / (baseline_volume + epsilon)))
            log_rate_eps = log_volume_change_eps / delta_months
        else:
            log_volume_change_eps = np.nan
            log_rate_eps = np.nan

        enlarged = bool(relative_change > args.enlarged_relative_threshold_percent) if not pd.isna(relative_change) else False
        increased_any = bool(relative_change > 0.0) if not pd.isna(relative_change) else False
        baseline_diameter = float(pre["longest_diameter_3d_mm"])
        small = bool(baseline_diameter < args.small_lesion_diameter_mm)
        small_lt5 = bool(baseline_diameter < 5.0)
        small_lt10 = bool(baseline_diameter < 10.0)
        ambiguous_merge = bool(str(status["status"]) == "merged_into_followup_component" or uses_allocation)
        split = bool(str(status["status"]) == "split")

        rows.append(
            {
                "patient": patient,
                "baseline_time_index": baseline_time,
                "followup_time_index": followup_time,
                "baseline_study_id": baseline_meta.get("study_id") or pre.get("study_id"),
                "followup_study_id": followup_meta.get("study_id"),
                "baseline_date": baseline_meta.get("date_string"),
                "followup_date": followup_meta.get("date_string"),
                "delta_t_days": delta_days,
                "delta_t_months": delta_months,
                "baseline_lesion_id": pre_id,
                "matched_post_lesion_ids": ";".join(matched_ids),
                "matched_post_lesion_count": len(matched_ids),
                "lesion_status": status["status"],
                "baseline_component_label": int(pre["component_label"]),
                "baseline_volume_mm3": baseline_volume,
                "baseline_volume_ml": baseline_volume / 1000.0,
                "post_rt_volume_sum_mm3": post_volume_sum,
                "post_rt_volume_allocated_mm3": post_volume_allocated,
                "post_rt_volume_for_response_mm3": post_volume_for_response,
                "post_rt_volume_for_response_ml": post_volume_for_response / 1000.0,
                "absolute_volume_change_mm3": absolute_change,
                "absolute_volume_change_ml": absolute_change / 1000.0,
                "relative_volume_change_percent": relative_change,
                "volume_ratio_post_pre": volume_ratio,
                "log_volume_change": log_volume_change,
                "log_volume_change_rate_per_month": log_rate,
                "log_volume_change_epsilon": log_volume_change_eps,
                "log_volume_change_rate_epsilon_per_month": log_rate_eps,
                "disappeared_lesion": bool(disappeared),
                "enlarged_lesion": enlarged,
                "volume_increased_any": increased_any,
                "small_lesion": small,
                "small_lesion_threshold_mm": args.small_lesion_diameter_mm,
                "small_lesion_lt5mm": small_lt5,
                "small_lesion_lt10mm": small_lt10,
                "small_lesion_response_evaluable": bool(small and not pd.isna(relative_change)),
                "response_category": response_category(relative_change, disappeared, enlarged, args.shrinkage_threshold_percent),
                "ambiguous_merge": ambiguous_merge,
                "split_from_baseline": split,
                "uses_allocated_merge_volume": bool(args.use_allocated_merge_volume and uses_allocation),
                "baseline_longest_diameter_3d_mm": baseline_diameter,
                "baseline_longest_axial_diameter_mm": float(pre.get("longest_axial_diameter_mm", np.nan)),
                "baseline_centroid_x_mm": float(pre["centroid_x_mm"]),
                "baseline_centroid_y_mm": float(pre["centroid_y_mm"]),
                "baseline_centroid_z_mm": float(pre["centroid_z_mm"]),
                "baseline_location_label": pre.get("location_label"),
                "match_methods": ";".join(sorted(set(edges["match_method"].astype(str)))) if not edges.empty else "",
                "edge_count": int(len(edges)),
            }
        )
    return pd.DataFrame(rows)


def compute_new_lesion_rows(
    lesion_df: pd.DataFrame,
    status_df: pd.DataFrame,
    metadata: Dict[Tuple[str, int], Dict[str, object]],
    args: argparse.Namespace,
) -> pd.DataFrame:
    lesion_by_id = lesion_df.set_index("lesion_id", drop=False)
    rows: List[Dict[str, object]] = []
    new_status = status_df[
        (status_df["lesion_role"] == "followup")
        & (status_df["status"] == "new_lesion_distant_brain_failure_candidate")
    ].copy()
    for _, status in new_status.iterrows():
        lesion_id = str(status["lesion_id"])
        if lesion_id not in lesion_by_id.index:
            continue
        lesion = lesion_by_id.loc[lesion_id]
        patient = str(status["patient"])
        followup_time = int(status["followup_time_index"])
        baseline_time = int(lesion_df[lesion_df["patient"] == patient]["time_index"].min())
        baseline_meta = metadata.get((patient, baseline_time), {})
        followup_meta = metadata.get((patient, followup_time), {})
        delta_days, delta_months = interval_months(
            baseline_meta.get("date"),
            followup_meta.get("date"),
            args.days_per_month,
        )
        rows.append(
            {
                "patient": patient,
                "baseline_time_index": baseline_time,
                "followup_time_index": followup_time,
                "baseline_date": baseline_meta.get("date_string"),
                "followup_date": followup_meta.get("date_string"),
                "delta_t_days": delta_days,
                "delta_t_months": delta_months,
                "new_lesion_id": lesion_id,
                "new_lesion": True,
                "volume_mm3": float(lesion["volume_mm3"]),
                "volume_ml": float(lesion["volume_ml"]),
                "longest_diameter_3d_mm": float(lesion["longest_diameter_3d_mm"]),
                "longest_axial_diameter_mm": float(lesion.get("longest_axial_diameter_mm", np.nan)),
                "small_lesion": bool(float(lesion["longest_diameter_3d_mm"]) < args.small_lesion_diameter_mm),
                "centroid_x_mm": float(lesion["centroid_x_mm"]),
                "centroid_y_mm": float(lesion["centroid_y_mm"]),
                "centroid_z_mm": float(lesion["centroid_z_mm"]),
                "location_label": lesion.get("location_label"),
            }
        )
    return pd.DataFrame(rows)


NEW_LESION_COLUMNS = [
    "patient",
    "baseline_time_index",
    "followup_time_index",
    "baseline_date",
    "followup_date",
    "delta_t_days",
    "delta_t_months",
    "new_lesion_id",
    "new_lesion",
    "volume_mm3",
    "volume_ml",
    "longest_diameter_3d_mm",
    "longest_axial_diameter_mm",
    "small_lesion",
    "centroid_x_mm",
    "centroid_y_mm",
    "centroid_z_mm",
    "location_label",
]


def normalize_new_lesion_table(new_df: pd.DataFrame) -> pd.DataFrame:
    if new_df.empty:
        return pd.DataFrame(columns=NEW_LESION_COLUMNS)
    for column in NEW_LESION_COLUMNS:
        if column not in new_df.columns:
            new_df[column] = pd.NA
    return new_df


def append_zero_baseline_new_lesions(
    lesion_df: pd.DataFrame,
    timepoint_df: pd.DataFrame,
    new_df: pd.DataFrame,
    metadata: dict[tuple[str, int], dict[str, object]],
    args: argparse.Namespace,
) -> pd.DataFrame:
    """Treat follow-up lesions as new when the filtered baseline mask is empty."""
    if timepoint_df.empty:
        return normalize_new_lesion_table(new_df)

    rows: list[dict[str, object]] = []
    existing_ids = set()
    if not new_df.empty and "new_lesion_id" in new_df.columns:
        existing_ids = set(new_df["new_lesion_id"].astype(str))

    for patient, patient_tp in timepoint_df.groupby("patient", dropna=False):
        patient = str(patient)
        patient_tp = patient_tp.sort_values("time_index")
        if len(patient_tp) < 2:
            continue

        baseline = patient_tp.iloc[0]
        baseline_time = int(baseline["time_index"])
        baseline_count = int(baseline.get("kept_lesion_count", 0) or 0)
        if baseline_count > 0:
            continue

        baseline_meta = metadata.get((patient, baseline_time), {})
        for _, followup in patient_tp.iloc[1:].iterrows():
            followup_time = int(followup["time_index"])
            followup_count = int(followup.get("kept_lesion_count", 0) or 0)
            if followup_count <= 0:
                continue

            followup_meta = metadata.get((patient, followup_time), {})
            delta_days, delta_months = interval_months(
                baseline_meta.get("date"),
                followup_meta.get("date"),
                args.days_per_month,
            )
            followup_lesions = lesion_df[
                (lesion_df["patient"].astype(str) == patient)
                & (lesion_df["time_index"].astype(int) == followup_time)
            ]
            for _, lesion in followup_lesions.iterrows():
                lesion_id = str(lesion["lesion_id"])
                if lesion_id in existing_ids:
                    continue
                rows.append(
                    {
                        "patient": patient,
                        "baseline_time_index": baseline_time,
                        "followup_time_index": followup_time,
                        "baseline_date": baseline_meta.get("date_string"),
                        "followup_date": followup_meta.get("date_string"),
                        "delta_t_days": delta_days,
                        "delta_t_months": delta_months,
                        "new_lesion_id": lesion_id,
                        "new_lesion": True,
                        "volume_mm3": float(lesion["volume_mm3"]),
                        "volume_ml": float(lesion["volume_ml"]),
                        "longest_diameter_3d_mm": float(lesion["longest_diameter_3d_mm"]),
                        "longest_axial_diameter_mm": float(lesion.get("longest_axial_diameter_mm", pd.NA)),
                        "small_lesion": bool(float(lesion["longest_diameter_3d_mm"]) < args.small_lesion_diameter_mm),
                        "centroid_x_mm": float(lesion["centroid_x_mm"]),
                        "centroid_y_mm": float(lesion["centroid_y_mm"]),
                        "centroid_z_mm": float(lesion["centroid_z_mm"]),
                        "location_label": lesion.get("location_label"),
                    }
                )

    if rows:
        new_df = pd.concat([normalize_new_lesion_table(new_df), pd.DataFrame(rows)], ignore_index=True)
    return normalize_new_lesion_table(new_df)


def compute_patient_summary(response_df: pd.DataFrame, new_df: pd.DataFrame) -> pd.DataFrame:
    if response_df.empty:
        grouped = pd.DataFrame(columns=["patient", "followup_time_index"])
    else:
        grouped = response_df.groupby(["patient", "followup_time_index"], dropna=False).agg(
            baseline_lesions=("baseline_lesion_id", "count"),
            disappeared_lesions=("disappeared_lesion", "sum"),
            enlarged_lesions=("enlarged_lesion", "sum"),
            small_baseline_lesions=("small_lesion", "sum"),
            small_lt5mm_baseline_lesions=("small_lesion_lt5mm", "sum"),
            small_lt10mm_baseline_lesions=("small_lesion_lt10mm", "sum"),
            small_evaluable_lesions=("small_lesion_response_evaluable", "sum"),
            median_relative_volume_change_percent=("relative_volume_change_percent", "median"),
            mean_relative_volume_change_percent=("relative_volume_change_percent", "mean"),
            median_log_volume_change_rate_per_month=("log_volume_change_rate_per_month", "median"),
            total_baseline_volume_mm3=("baseline_volume_mm3", "sum"),
            total_post_rt_volume_for_response_mm3=("post_rt_volume_for_response_mm3", "sum"),
        ).reset_index()
    if new_df.empty:
        new_counts = pd.DataFrame(
            {
                "patient": pd.Series(dtype="object"),
                "followup_time_index": pd.Series(dtype="int64"),
                "new_lesions": pd.Series(dtype="int64"),
                "new_lesion_volume_mm3": pd.Series(dtype="float64"),
            }
        )
    else:
        new_counts = new_df.groupby(["patient", "followup_time_index"], dropna=False).agg(
            new_lesions=("new_lesion_id", "count"),
            new_lesion_volume_mm3=("volume_mm3", "sum"),
        ).reset_index()
    summary = grouped.merge(new_counts, on=["patient", "followup_time_index"], how="outer")
    if summary.empty:
        return summary
    zero_fill_columns = [
        "baseline_lesions",
        "disappeared_lesions",
        "enlarged_lesions",
        "small_baseline_lesions",
        "small_lt5mm_baseline_lesions",
        "small_lt10mm_baseline_lesions",
        "small_evaluable_lesions",
        "total_baseline_volume_mm3",
        "total_post_rt_volume_for_response_mm3",
    ]
    for column in zero_fill_columns:
        if column not in summary.columns:
            summary[column] = 0
        summary[column] = summary[column].astype("float64").fillna(0)
    summary["new_lesions"] = summary["new_lesions"].astype("float64").fillna(0).astype(int)
    summary["new_lesion_volume_mm3"] = summary["new_lesion_volume_mm3"].astype("float64").fillna(0.0)
    summary["total_absolute_volume_change_mm3"] = (
        summary["total_post_rt_volume_for_response_mm3"] - summary["total_baseline_volume_mm3"]
    )
    summary["total_relative_volume_change_percent"] = (
        summary["total_absolute_volume_change_mm3"] / summary["total_baseline_volume_mm3"].replace(0, pd.NA) * 100.0
    )
    return summary


def write_outputs(
    response_df: pd.DataFrame,
    new_df: pd.DataFrame,
    patient_summary_df: pd.DataFrame,
    output_dir: Path,
    output_prefix: str,
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    response_csv = output_dir / f"{output_prefix}_baseline_lesion_response.csv"
    new_csv = output_dir / f"{output_prefix}_new_lesions.csv"
    patient_csv = output_dir / f"{output_prefix}_patient_summary.csv"
    summary_json = output_dir / f"{output_prefix}_summary.json"

    response_df.to_csv(response_csv, index=False)
    new_df.to_csv(new_csv, index=False)
    patient_summary_df.to_csv(patient_csv, index=False)

    run_summary = {
        "created_at": datetime.now().isoformat(),
        "lesion_table": str(args.lesion_table),
        "timepoint_table": str(args.timepoint_table),
        "edge_table": str(args.edge_table),
        "status_table": str(args.status_table),
        "registered_dir": str(args.registered_dir),
        "output_dir": str(output_dir),
        "outputs": {
            "baseline_response_csv": str(response_csv),
            "new_lesions_csv": str(new_csv),
            "patient_summary_csv": str(patient_csv),
            "summary_json": str(summary_json),
        },
        "baseline_response_rows": int(len(response_df)),
        "new_lesions": int(len(new_df)),
        "patients": int(response_df["patient"].nunique()) if not response_df.empty else 0,
        "patient_followup_comparisons": int(
            response_df[["patient", "followup_time_index"]].drop_duplicates().shape[0]
        ) if not response_df.empty else 0,
        "disappeared_lesions": int(response_df["disappeared_lesion"].sum()) if not response_df.empty else 0,
        "enlarged_lesions": int(response_df["enlarged_lesion"].sum()) if not response_df.empty else 0,
        "small_baseline_lesions": int(response_df["small_lesion"].sum()) if not response_df.empty else 0,
        "small_lt5mm_baseline_lesions": int(response_df["small_lesion_lt5mm"].sum()) if not response_df.empty else 0,
        "small_lt10mm_baseline_lesions": int(response_df["small_lesion_lt10mm"].sum()) if not response_df.empty else 0,
        "parameters": {
            "days_per_month": args.days_per_month,
            "small_lesion_diameter_mm": args.small_lesion_diameter_mm,
            "enlarged_relative_threshold_percent": args.enlarged_relative_threshold_percent,
            "shrinkage_threshold_percent": args.shrinkage_threshold_percent,
            "use_allocated_merge_volume": args.use_allocated_merge_volume,
            "log_epsilon_mm3": args.log_epsilon_mm3,
        },
    }
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lesion-table", required=True, help="Lesion CSV from extract_lesion_metrics")
    parser.add_argument("--timepoint-table", required=True, help="Timepoint CSV from extract_lesion_metrics")
    parser.add_argument("--edge-table", required=True, help="Edge CSV from match_lesions")
    parser.add_argument("--status-table", required=True, help="Lesion status CSV from match_lesions")
    parser.add_argument("--registered-dir", required=True, help="Registered directory with per-exam metadata JSON (exam dates)")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--output-prefix", default="prediction_lesion_response", help="Output file prefix")
    parser.add_argument("--days-per-month", type=float, default=30.4375, help="Days used to convert intervals to months")
    parser.add_argument("--small-lesion-diameter-mm", type=float, default=10.0, help="Small-lesion threshold by baseline 3D diameter")
    parser.add_argument("--enlarged-relative-threshold-percent", type=float, default=20.0, help="Relative change threshold for enlarged lesion")
    parser.add_argument("--shrinkage-threshold-percent", type=float, default=30.0, help="Relative decrease threshold for decreased response category")
    parser.add_argument("--log-epsilon-mm3", type=float, default=0.25, help="Pseudovolume for optional epsilon log-rate when post volume is zero")
    parser.set_defaults(use_allocated_merge_volume=True)
    parser.add_argument("--use-allocated-merge-volume", dest="use_allocated_merge_volume", action="store_true")
    parser.add_argument("--no-use-allocated-merge-volume", dest="use_allocated_merge_volume", action="store_false")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.lesion_table = Path(args.lesion_table)
    args.timepoint_table = Path(args.timepoint_table)
    args.edge_table = Path(args.edge_table)
    args.status_table = Path(args.status_table)
    args.registered_dir = Path(args.registered_dir)
    args.output_dir = Path(args.output_dir)

    lesion_df = read_table(args.lesion_table)
    timepoint_df = read_table(args.timepoint_table) if args.timepoint_table.is_file() else pd.DataFrame()
    edges_df = read_table(args.edge_table)
    status_df = read_table(args.status_table)
    if lesion_df.empty:
        raise ValueError(f"Lesion table is empty: {args.lesion_table}")
    if status_df.empty:
        raise ValueError(f"Status table is empty: {args.status_table}")
    status_df = add_zero_lesion_followup_statuses(lesion_df, status_df, timepoint_df)

    cases = [(row["patient"], int(row["time_index"])) for _, row in lesion_df.iterrows()]
    if not timepoint_df.empty:
        cases.extend((row["patient"], int(row["time_index"])) for _, row in timepoint_df.iterrows())
    if not status_df.empty:
        cases.extend((row["patient"], int(row["followup_time_index"])) for _, row in status_df.iterrows())
    metadata = metadata_date_map(args.registered_dir, cases)

    response_df = compute_baseline_response_rows(lesion_df, edges_df, status_df, metadata, args)
    new_df = normalize_new_lesion_table(compute_new_lesion_rows(lesion_df, status_df, metadata, args))
    new_df = append_zero_baseline_new_lesions(lesion_df, timepoint_df, new_df, metadata, args)
    patient_summary_df = compute_patient_summary(response_df, new_df)
    write_outputs(response_df, new_df, patient_summary_df, args.output_dir, args.output_prefix, args)
    print(
        "Done. "
        f"baseline_response_rows={len(response_df)} "
        f"new_lesions={len(new_df)} "
        f"patients={response_df['patient'].nunique() if not response_df.empty else 0} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
