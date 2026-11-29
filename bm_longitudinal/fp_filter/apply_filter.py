#!/usr/bin/env python3
"""Remove candidates classified as likely false positives and write filtered masks.

Decision per candidate (from ``candidate_oof_predictions.csv``):

* ``p_true_oof >= t_high`` (0.80)      -> ``high_confidence_true`` (kept)
* ``p_true_oof <  t_low_fold``         -> ``likely_fp`` (removed)
* otherwise                            -> ``review`` (kept)

No diameter cap is applied unless ``--max-auto-remove-diameter-mm`` is given.
Output masks: ``<output-dir>/<patient>/<patient>_<t>_to_time0_prediction_fpfiltered.nii.gz``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi

from .common import (
    connectivity_structure,
    filtered_prediction_path,
    read_image_array,
    registered_path,
    write_json,
)


def assign_decision(row: pd.Series, t_high: float, max_auto_remove_diameter_mm: float | None) -> tuple[str, str]:
    score = float(row["p_true_oof"])
    threshold = float(row["t_low_fold"])
    diameter = float(row.get("diameter_mm", np.inf))
    if score >= float(t_high):
        return "high_confidence_true", "p_true_oof_ge_t_high"
    if score < threshold:
        if max_auto_remove_diameter_mm is None:
            return "likely_fp", "p_true_below_fold_threshold_no_diameter_cap"
        if diameter < float(max_auto_remove_diameter_mm):
            return "likely_fp", "p_true_below_fold_threshold_and_below_diameter_cap"
        return "review", "p_true_below_fold_threshold_but_large_candidate"
    return "review", "between_thresholds_or_low_confidence_true"


def build_decisions(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    decisions = df.copy()
    labels: List[str] = []
    reasons: List[str] = []
    for _, row in decisions.iterrows():
        label, reason = assign_decision(row, args.t_high, args.max_auto_remove_diameter_mm)
        labels.append(label)
        reasons.append(reason)
    decisions["filter_label"] = labels
    decisions["decision_reason"] = reasons
    decisions["remove_component"] = decisions["filter_label"].eq("likely_fp")
    return decisions


def resolve_prediction_path(group: pd.DataFrame, registered_dir: Path, patient: str, time_index: int) -> tuple[Path | None, List[Path]]:
    candidate_paths = [registered_path(registered_dir, patient, time_index, "prediction")]
    if "prediction_path" in group.columns:
        raw_value = group["prediction_path"].iloc[0]
        if pd.notna(raw_value):
            raw_path = Path(str(raw_value))
            if raw_path not in candidate_paths:
                candidate_paths.append(raw_path)
    for path in candidate_paths:
        if path.is_file():
            return path, candidate_paths
    return None, candidate_paths


def skipped_mask_summary(group: pd.DataFrame, patient: str, time_index: int, candidate_paths: List[Path]) -> Dict[str, object]:
    return {
        "patient": patient,
        "time_index": time_index,
        "prediction_path": "",
        "filtered_prediction_path": "",
        "candidate_prediction_paths": ";".join(str(path) for path in candidate_paths),
        "input_components_labeled": 0,
        "candidate_rows": int(len(group)),
        "removed_components": 0,
        "kept_components": int(len(group)),
        "input_voxels": 0,
        "output_voxels": 0,
        "removed_voxels": 0,
        "mask_written": False,
        "skipped": True,
        "skip_reason": "missing_prediction_file",
    }


def output_mask_for_group(group: pd.DataFrame, registered_dir: Path, output_dir: Path, args: argparse.Namespace) -> Dict[str, object]:
    patient = str(group["patient"].iloc[0])
    time_index = int(group["time_index"].iloc[0])
    pred_path, candidate_paths = resolve_prediction_path(group, registered_dir, patient, time_index)
    if pred_path is None:
        return skipped_mask_summary(group, patient, time_index, candidate_paths)
    image, array = read_image_array(pred_path, np.float32)
    mask = array > args.pred_threshold
    labeled, component_count = ndi.label(mask, structure=connectivity_structure(args.connectivity))
    remove_labels = set(int(value) for value in group.loc[group["remove_component"], "component_label"])
    remove_mask = np.isin(labeled, list(remove_labels)) if remove_labels else np.zeros_like(mask, dtype=bool)
    output_mask = mask & (~remove_mask)
    output_path = filtered_prediction_path(output_dir, patient, time_index)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_image = sitk.GetImageFromArray(output_mask.astype(np.uint8))
    output_image.CopyInformation(image)
    sitk.WriteImage(output_image, str(output_path), True)
    return {
        "patient": patient,
        "time_index": time_index,
        "prediction_path": str(pred_path),
        "filtered_prediction_path": str(output_path),
        "input_components_labeled": int(component_count),
        "candidate_rows": int(len(group)),
        "removed_components": int(len(remove_labels)),
        "kept_components": int(len(group) - len(remove_labels)),
        "input_voxels": int(mask.sum()),
        "output_voxels": int(output_mask.sum()),
        "removed_voxels": int(remove_mask.sum()),
        "mask_written": True,
        "skipped": False,
        "skip_reason": "",
    }


def apply_filter(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(args.candidate_predictions, dtype={"patient": str})
    if df.empty:
        raise ValueError(f"Candidate predictions are empty: {args.candidate_predictions}")
    required = {"patient", "time_index", "component_label", "p_true_oof", "t_low_fold", "diameter_mm"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Candidate predictions missing required columns: {missing}")
    decisions = build_decisions(df, args)
    rows: List[Dict[str, object]] = []
    grouped = list(decisions.groupby(["patient", "time_index"], dropna=False))
    for index, ((_patient, _time_index), group) in enumerate(grouped, start=1):
        row = output_mask_for_group(group, args.registered_dir, args.output_dir, args)
        rows.append(row)
        if row.get("skipped"):
            print(
                f"skip {index}/{len(grouped)}: {row['patient']} t{row['time_index']} "
                f"reason={row['skip_reason']}",
                flush=True,
            )
        elif index == 1 or index % 25 == 0 or index == len(grouped):
            print(
                f"masks {index}/{len(grouped)}: {row['patient']} t{row['time_index']} "
                f"removed={row['removed_components']}",
                flush=True,
            )
    return decisions, pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate-predictions", required=True, help="candidate_oof_predictions.csv from train_filter")
    parser.add_argument("--registered-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--t-high", type=float, default=0.80)
    parser.add_argument(
        "--max-auto-remove-diameter-mm",
        type=float,
        default=None,
        help="Optional diameter cap for automatic FP removal; disabled by default.",
    )
    parser.add_argument("--pred-threshold", type=float, default=0.5)
    parser.add_argument("--connectivity", type=int, default=26, choices=(6, 18, 26))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.candidate_predictions = Path(args.candidate_predictions)
    args.registered_dir = Path(args.registered_dir)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    decisions, mask_summary = apply_filter(args)
    decisions_path = args.output_dir / "candidate_decisions.csv"
    removed_path = args.output_dir / "removed_components.csv"
    mask_summary_path = args.output_dir / "mask_summary.csv"
    summary_path = args.output_dir / "apply_filter_summary.json"
    decisions.to_csv(decisions_path, index=False)
    decisions.loc[decisions["remove_component"]].to_csv(removed_path, index=False)
    mask_summary.to_csv(mask_summary_path, index=False)
    likely_fp_count = int(decisions["remove_component"].sum())
    removed_count = int(mask_summary["removed_components"].sum()) if not mask_summary.empty else 0
    skipped_count = int(mask_summary["skipped"].sum()) if "skipped" in mask_summary.columns else 0
    masks_written = int(mask_summary["mask_written"].sum()) if "mask_written" in mask_summary.columns else len(mask_summary)
    if not mask_summary.empty and "mask_written" in mask_summary.columns:
        written_pairs = {
            (str(row.patient), int(row.time_index))
            for row in mask_summary.loc[mask_summary["mask_written"]].itertuples(index=False)
        }
        written_decision_mask = [
            (str(row.patient), int(row.time_index)) in written_pairs for row in decisions.itertuples(index=False)
        ]
        likely_fp_written_count = int(decisions.loc[written_decision_mask, "remove_component"].sum())
    else:
        likely_fp_written_count = likely_fp_count
    write_json(
        summary_path,
        {
            "created_at": datetime.now().isoformat(),
            "candidate_predictions": str(args.candidate_predictions),
            "registered_dir": str(args.registered_dir),
            "output_dir": str(args.output_dir),
            "candidate_decisions": str(decisions_path),
            "removed_components": str(removed_path),
            "mask_summary": str(mask_summary_path),
            "candidates": int(len(decisions)),
            "likely_fp_candidates": likely_fp_count,
            "likely_fp_candidates_in_written_masks": likely_fp_written_count,
            "removed_components_in_masks": removed_count,
            "masks_written": masks_written,
            "skipped_masks": skipped_count,
            "removed_count_matches_decisions": bool(likely_fp_written_count == removed_count),
            "t_high": float(args.t_high),
            "max_auto_remove_diameter_mm": (
                None if args.max_auto_remove_diameter_mm is None else float(args.max_auto_remove_diameter_mm)
            ),
        },
    )
    print(
        f"Done. likely_fp={likely_fp_count} masks_written={masks_written} skipped={skipped_count} "
        f"output_dir={args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
