#!/usr/bin/env python3
"""Extract one feature row per predicted connected component (candidate).

Each 26-connected component of the binary prediction (baseline space) becomes
a candidate. Features cover size/shape, location, mean-probability statistics,
T1CE/T1/(T1CE-T1) contrast against a 3 mm peri-lesional shell, and
direction-aware longitudinal context from the patient's other exams. The
pseudo-label ``target`` is 1 when the component overlaps the reference mask
of the same exam, and 0 otherwise.

Output: ``<output-dir>/candidate_table.csv`` (+ ``skipped_timepoints.csv`` and
``extract_candidates_summary.json``).
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .common import (
    bbox_and_shape_features,
    centroid_features,
    component_slices,
    connectivity_structure,
    discover_prediction_cases,
    finite_stats,
    limit_cases_by_patient,
    local_component_mask,
    read_image_array,
    registered_path,
    same_geometry,
    shell_contrast_features,
    stem,
    to_jsonable,
    top_fraction_mean,
    write_json,
)


def candidate_id(patient: str, time_index: int, component_label: int) -> str:
    return f"{patient}_t{int(time_index):02d}_C{int(component_label):04d}"


def optional_array(path: Path, reference_image, reference_shape: Tuple[int, int, int]) -> Tuple[Optional[object], Optional[np.ndarray], str]:
    if not path.is_file():
        return None, None, "missing"
    image, array = read_image_array(path, np.float32)
    if array.shape != reference_shape or not same_geometry(reference_image, image):
        return image, None, "geometry_mismatch"
    return image, array, "loaded"


def load_timepoint(
    registered_dir: Path,
    patient: str,
    time_index: int,
    pred_path: Path,
    pred_threshold: float,
    label_threshold: float,
    connectivity: int,
) -> Tuple[Optional[Dict[str, object]], Optional[Dict[str, object]]]:
    pred_image, pred_array = read_image_array(pred_path, np.float32)
    pred_mask = pred_array > pred_threshold
    structure = connectivity_structure(connectivity)
    pred_labeled, pred_count = ndi.label(pred_mask, structure=structure)

    label_path = registered_path(registered_dir, patient, time_index, "label")
    if not label_path.is_file():
        return None, {
            "patient": patient,
            "time_index": time_index,
            "prediction_path": str(pred_path),
            "reason": "missing_label",
            "label_path": str(label_path),
        }
    label_image, label_array = read_image_array(label_path, np.float32)
    if label_array.shape != pred_array.shape or not same_geometry(pred_image, label_image):
        return None, {
            "patient": patient,
            "time_index": time_index,
            "prediction_path": str(pred_path),
            "label_path": str(label_path),
            "reason": "label_geometry_mismatch",
        }
    label_mask = label_array > label_threshold
    label_labeled, label_count = ndi.label(label_mask, structure=structure)

    probability_path = registered_path(registered_dir, patient, time_index, "probability")
    t1ce_path = registered_path(registered_dir, patient, time_index, "t1ce")
    t1_path = registered_path(registered_dir, patient, time_index, "t1")
    _, prob_array, prob_status = optional_array(probability_path, pred_image, pred_array.shape)
    _, t1ce_array, t1ce_status = optional_array(t1ce_path, pred_image, pred_array.shape)
    _, t1_array, t1_status = optional_array(t1_path, pred_image, pred_array.shape)

    slices = ndi.find_objects(pred_labeled)
    spacing_xyz = np.asarray(pred_image.GetSpacing(), dtype=np.float64)
    spacing_zyx = spacing_xyz[::-1]
    voxel_volume_mm3 = float(np.prod(spacing_xyz))
    component_centroids: Dict[int, np.ndarray] = {}
    component_voxels: Dict[int, int] = {}
    for component_label in range(1, int(pred_count) + 1):
        sl = slices[component_label - 1]
        if sl is None:
            continue
        local = pred_labeled[sl] == component_label
        coords_local = np.argwhere(local)
        if coords_local.size == 0:
            continue
        offset = np.asarray([axis_slice.start for axis_slice in sl], dtype=np.float64)
        coords = coords_local.astype(np.float64) + offset
        component_centroids[component_label] = coords.mean(axis=0) * spacing_zyx
        component_voxels[component_label] = int(len(coords_local))

    return {
        "patient": patient,
        "time_index": int(time_index),
        "study_id": study_id_from_metadata(registered_dir, patient, time_index),
        "prediction_path": pred_path,
        "probability_path": probability_path,
        "label_path": label_path,
        "t1ce_path": t1ce_path,
        "t1_path": t1_path,
        "prediction_image": pred_image,
        "shape": pred_array.shape,
        "spacing_xyz": spacing_xyz,
        "spacing_zyx": spacing_zyx,
        "voxel_volume_mm3": voxel_volume_mm3,
        "pred_mask": pred_mask,
        "pred_labeled": pred_labeled,
        "pred_count": int(pred_count),
        "pred_slices": slices,
        "pred_dil1": ndi.binary_dilation(pred_mask, structure=structure, iterations=1),
        "pred_dil2": ndi.binary_dilation(pred_mask, structure=structure, iterations=2),
        "label_mask": label_mask,
        "label_labeled": label_labeled,
        "label_count": int(label_count),
        "probability": prob_array,
        "t1ce": t1ce_array,
        "t1": t1_array,
        "probability_status": prob_status,
        "t1ce_status": t1ce_status,
        "t1_status": t1_status,
        "component_centroids": component_centroids,
        "component_voxels": component_voxels,
    }, None


def study_id_from_metadata(registered_dir: Path, patient: str, time_index: int) -> Optional[str]:
    path = registered_dir / patient / f"{stem(patient, time_index)}.json"
    if not path.is_file():
        return None
    try:
        import json

        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("study_id")
    except Exception:
        return None


def probability_features(values: np.ndarray, voxel_volume_mm3: float) -> Dict[str, float]:
    row = finite_stats(values, "prob")
    row["prob_integral"] = row["prob_sum"] * float(voxel_volume_mm3) if np.isfinite(row["prob_sum"]) else np.nan
    row["prob_top10_mean"] = top_fraction_mean(values, 0.10)
    return row


def intensity_features(
    cache: Dict[str, object],
    local_slice: Sequence[slice],
    local_component: np.ndarray,
    shell_radius_mm: float,
) -> Dict[str, float]:
    spacing_zyx = cache["spacing_zyx"]
    t1ce = cache["t1ce"]
    t1 = cache["t1"]
    row: Dict[str, float] = {}
    row.update(shell_contrast_features(t1ce, local_slice, local_component, spacing_zyx, shell_radius_mm, "t1ce"))
    row.update(shell_contrast_features(t1, local_slice, local_component, spacing_zyx, shell_radius_mm, "t1"))
    if t1ce is not None and t1 is not None:
        enhancement = t1ce - t1
    else:
        enhancement = None
    row.update(shell_contrast_features(enhancement, local_slice, local_component, spacing_zyx, shell_radius_mm, "enhancement"))
    return row


def label_overlap_features(cache: Dict[str, object], coords_zyx: np.ndarray) -> Dict[str, object]:
    label_labeled = cache["label_labeled"]
    label_values = label_labeled[tuple(coords_zyx.T)]
    overlapping = sorted(int(value) for value in np.unique(label_values) if int(value) > 0)
    overlap_voxels = int((label_values > 0).sum())
    return {
        "pseudo_target": int(overlap_voxels > 0),
        "target": int(overlap_voxels > 0),
        "is_false_positive": bool(overlap_voxels == 0),
        "label_overlap_voxels": overlap_voxels,
        "overlapping_label_count": int(len(overlapping)),
        "overlapping_label_components": ";".join(str(value) for value in overlapping),
    }


def longitudinal_features(
    cache: Dict[str, object],
    patient_caches: Sequence[Dict[str, object]],
    component_label: int,
    local_slice: Sequence[slice],
    local_component: np.ndarray,
    coords_zyx: np.ndarray,
) -> Dict[str, object]:
    voxel_count = int(local_component.sum())
    current_time_index = int(cache["time_index"])
    current_volume_mm3 = float(voxel_count * float(cache["voxel_volume_mm3"]))
    centroid = cache["component_centroids"].get(component_label)
    row: Dict[str, object] = {
        "long_other_timepoints": 0,
        "long_other_same_shape_timepoints": 0,
        "long_prev_timepoints": 0,
        "long_next_timepoints": 0,
        "long_prev_same_shape_timepoints": 0,
        "long_next_same_shape_timepoints": 0,
        "long_pred_overlap_voxels_max": 0,
        "long_pred_dil1_overlap_voxels_max": 0,
        "long_pred_dil2_overlap_voxels_max": 0,
        "long_prev_pred_overlap_voxels_max": 0,
        "long_prev_pred_dil1_overlap_voxels_max": 0,
        "long_prev_pred_dil2_overlap_voxels_max": 0,
        "long_next_pred_overlap_voxels_max": 0,
        "long_next_pred_dil1_overlap_voxels_max": 0,
        "long_next_pred_dil2_overlap_voxels_max": 0,
        "long_pred_overlap_fraction_max": 0.0,
        "long_pred_dil1_overlap_fraction_max": 0.0,
        "long_pred_dil2_overlap_fraction_max": 0.0,
        "long_prev_pred_overlap_fraction_max": 0.0,
        "long_prev_pred_dil1_overlap_fraction_max": 0.0,
        "long_prev_pred_dil2_overlap_fraction_max": 0.0,
        "long_next_pred_overlap_fraction_max": 0.0,
        "long_next_pred_dil1_overlap_fraction_max": 0.0,
        "long_next_pred_dil2_overlap_fraction_max": 0.0,
        "long_nearest_centroid_distance_mm": np.nan,
        "long_prev_nearest_centroid_distance_mm": np.nan,
        "long_next_nearest_centroid_distance_mm": np.nan,
        "long_prev_nearest_volume_mm3": np.nan,
        "long_next_nearest_volume_mm3": np.nan,
        "long_prev_to_current_volume_delta_mm3": np.nan,
        "long_prev_to_current_volume_ratio": np.nan,
        "long_prev_to_current_volume_log_ratio": np.nan,
        "long_current_to_next_volume_delta_mm3": np.nan,
        "long_current_to_next_volume_ratio": np.nan,
        "long_current_to_next_volume_log_ratio": np.nan,
        "long_opposite_prob_max": np.nan,
        "long_opposite_prob_mean": np.nan,
        "long_opposite_t1ce_component_median": np.nan,
    }
    nearest_distances: List[float] = []
    prev_nearest_matches: List[Tuple[float, float]] = []
    next_nearest_matches: List[Tuple[float, float]] = []
    opposite_prob_max: List[float] = []
    opposite_prob_mean: List[float] = []
    opposite_t1ce_median: List[float] = []
    for other in patient_caches:
        if other is cache:
            continue
        other_time_index = int(other["time_index"])
        if other_time_index < current_time_index:
            direction = "prev"
            row["long_prev_timepoints"] = int(row["long_prev_timepoints"]) + 1
        elif other_time_index > current_time_index:
            direction = "next"
            row["long_next_timepoints"] = int(row["long_next_timepoints"]) + 1
        else:
            direction = ""
        row["long_other_timepoints"] = int(row["long_other_timepoints"]) + 1
        if tuple(other["shape"]) != tuple(cache["shape"]):
            continue
        row["long_other_same_shape_timepoints"] = int(row["long_other_same_shape_timepoints"]) + 1
        if direction:
            row[f"long_{direction}_same_shape_timepoints"] = int(row[f"long_{direction}_same_shape_timepoints"]) + 1
        for source_key, output_key in [
            ("pred_mask", "long_pred_overlap_voxels_max"),
            ("pred_dil1", "long_pred_dil1_overlap_voxels_max"),
            ("pred_dil2", "long_pred_dil2_overlap_voxels_max"),
        ]:
            count = int(other[source_key][tuple(local_slice)][local_component].sum())
            row[output_key] = max(int(row[output_key]), count)
            if direction:
                direction_key = output_key.replace("long_", f"long_{direction}_", 1)
                row[direction_key] = max(int(row[direction_key]), count)
        other_centroids = other["component_centroids"]
        if centroid is not None and other_centroids:
            distance_rows = [
                (float(np.linalg.norm(centroid - other_centroid)), int(other_label))
                for other_label, other_centroid in other_centroids.items()
            ]
            nearest_distance, nearest_label = min(distance_rows, key=lambda item: item[0])
            nearest_distances.append(nearest_distance)
            nearest_voxels = int(other["component_voxels"].get(nearest_label, 0))
            nearest_volume_mm3 = float(nearest_voxels * float(other["voxel_volume_mm3"]))
            if direction == "prev":
                prev_nearest_matches.append((nearest_distance, nearest_volume_mm3))
            elif direction == "next":
                next_nearest_matches.append((nearest_distance, nearest_volume_mm3))
        if other["probability"] is not None:
            values = other["probability"][tuple(coords_zyx.T)]
            values = values[np.isfinite(values)]
            if values.size:
                opposite_prob_max.append(float(values.max()))
                opposite_prob_mean.append(float(values.mean()))
        if other["t1ce"] is not None:
            values = other["t1ce"][tuple(coords_zyx.T)]
            values = values[np.isfinite(values)]
            if values.size:
                opposite_t1ce_median.append(float(np.median(values)))
    if voxel_count:
        row["long_pred_overlap_fraction_max"] = float(row["long_pred_overlap_voxels_max"] / voxel_count)
        row["long_pred_dil1_overlap_fraction_max"] = float(row["long_pred_dil1_overlap_voxels_max"] / voxel_count)
        row["long_pred_dil2_overlap_fraction_max"] = float(row["long_pred_dil2_overlap_voxels_max"] / voxel_count)
        row["long_prev_pred_overlap_fraction_max"] = float(row["long_prev_pred_overlap_voxels_max"] / voxel_count)
        row["long_prev_pred_dil1_overlap_fraction_max"] = float(row["long_prev_pred_dil1_overlap_voxels_max"] / voxel_count)
        row["long_prev_pred_dil2_overlap_fraction_max"] = float(row["long_prev_pred_dil2_overlap_voxels_max"] / voxel_count)
        row["long_next_pred_overlap_fraction_max"] = float(row["long_next_pred_overlap_voxels_max"] / voxel_count)
        row["long_next_pred_dil1_overlap_fraction_max"] = float(row["long_next_pred_dil1_overlap_voxels_max"] / voxel_count)
        row["long_next_pred_dil2_overlap_fraction_max"] = float(row["long_next_pred_dil2_overlap_voxels_max"] / voxel_count)
    if nearest_distances:
        row["long_nearest_centroid_distance_mm"] = float(min(nearest_distances))
    if prev_nearest_matches:
        prev_distance, prev_volume_mm3 = min(prev_nearest_matches, key=lambda item: item[0])
        row["long_prev_nearest_centroid_distance_mm"] = float(prev_distance)
        row["long_prev_nearest_volume_mm3"] = float(prev_volume_mm3)
        row["long_prev_to_current_volume_delta_mm3"] = float(current_volume_mm3 - prev_volume_mm3)
        row["long_prev_to_current_volume_ratio"] = (
            float(current_volume_mm3 / prev_volume_mm3) if prev_volume_mm3 > 0 else np.nan
        )
        row["long_prev_to_current_volume_log_ratio"] = float(np.log1p(current_volume_mm3) - np.log1p(prev_volume_mm3))
    if next_nearest_matches:
        next_distance, next_volume_mm3 = min(next_nearest_matches, key=lambda item: item[0])
        row["long_next_nearest_centroid_distance_mm"] = float(next_distance)
        row["long_next_nearest_volume_mm3"] = float(next_volume_mm3)
        row["long_current_to_next_volume_delta_mm3"] = float(next_volume_mm3 - current_volume_mm3)
        row["long_current_to_next_volume_ratio"] = (
            float(next_volume_mm3 / current_volume_mm3) if current_volume_mm3 > 0 else np.nan
        )
        row["long_current_to_next_volume_log_ratio"] = float(np.log1p(next_volume_mm3) - np.log1p(current_volume_mm3))
    if opposite_prob_max:
        row["long_opposite_prob_max"] = float(max(opposite_prob_max))
        row["long_opposite_prob_mean"] = float(max(opposite_prob_mean))
    if opposite_t1ce_median:
        row["long_opposite_t1ce_component_median"] = float(max(opposite_t1ce_median))
    return row


def extract_patient_features(
    registered_dir: Path,
    patient: str,
    patient_cases: Sequence[Tuple[int, Path]],
    args: argparse.Namespace,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    caches: List[Dict[str, object]] = []
    skipped: List[Dict[str, object]] = []
    for time_index, pred_path in patient_cases:
        cache, skip = load_timepoint(
            registered_dir=registered_dir,
            patient=patient,
            time_index=time_index,
            pred_path=pred_path,
            pred_threshold=args.pred_threshold,
            label_threshold=args.label_threshold,
            connectivity=args.connectivity,
        )
        if skip is not None:
            skipped.append(skip)
        if cache is not None:
            caches.append(cache)
    rows: List[Dict[str, object]] = []
    for cache in caches:
        spacing_xyz = cache["spacing_xyz"]
        spacing_zyx = cache["spacing_zyx"]
        pad_voxels = [int(np.ceil(args.shell_radius_mm / max(float(spacing), 1e-6))) + 2 for spacing in spacing_zyx]
        pred_labeled = cache["pred_labeled"]
        pred_slices = cache["pred_slices"]
        for component_label in range(1, int(cache["pred_count"]) + 1):
            component_slice = pred_slices[component_label - 1]
            if component_slice is None:
                continue
            component_local = pred_labeled[component_slice] == component_label
            coords_local = np.argwhere(component_local)
            if coords_local.size == 0:
                continue
            offsets = np.asarray([sl.start for sl in component_slice], dtype=np.int64)
            coords_zyx = coords_local + offsets
            local_slice = component_slices(coords_zyx, cache["shape"], pad_voxels)
            local_component = local_component_mask(coords_zyx, local_slice)

            row: Dict[str, object] = {
                "candidate_id": candidate_id(patient, cache["time_index"], component_label),
                "patient": patient,
                "time_index": int(cache["time_index"]),
                "study_id": cache["study_id"],
                "component_label": int(component_label),
                "prediction_path": str(cache["prediction_path"]),
                "probability_path": str(cache["probability_path"]),
                "label_path": str(cache["label_path"]),
                "t1ce_path": str(cache["t1ce_path"]),
                "t1_path": str(cache["t1_path"]),
                "probability_status": cache["probability_status"],
                "t1ce_status": cache["t1ce_status"],
                "t1_status": cache["t1_status"],
                "is_baseline_timepoint": int(int(cache["time_index"]) == 0),
                "is_followup_timepoint": int(int(cache["time_index"]) != 0),
            }
            row.update(label_overlap_features(cache, coords_zyx))
            row.update(bbox_and_shape_features(coords_zyx, spacing_xyz, cache["voxel_volume_mm3"]))
            row.update(centroid_features(coords_zyx, cache["shape"], spacing_xyz))
            if cache["probability"] is not None:
                prob_values = cache["probability"][tuple(coords_zyx.T)]
                row.update(probability_features(prob_values, cache["voxel_volume_mm3"]))
            else:
                row.update(probability_features(np.asarray([], dtype=np.float32), cache["voxel_volume_mm3"]))
            row.update(intensity_features(cache, local_slice, local_component, args.shell_radius_mm))
            row.update(longitudinal_features(cache, caches, component_label, local_slice, local_component, coords_zyx))
            rows.append(row)
    return rows, skipped


def build_candidate_table(args: argparse.Namespace) -> Tuple[pd.DataFrame, pd.DataFrame]:
    registered_dir = Path(args.registered_dir)
    cases = discover_prediction_cases(registered_dir)
    cases = limit_cases_by_patient(cases, args.limit_patients)
    if not cases:
        raise RuntimeError(f"No prediction cases found in {registered_dir}")
    grouped: Dict[str, List[Tuple[int, Path]]] = {}
    for (patient, time_index), pred_path in cases.items():
        grouped.setdefault(patient, []).append((time_index, pred_path))
    rows: List[Dict[str, object]] = []
    skipped: List[Dict[str, object]] = []
    for index, (patient, patient_cases) in enumerate(sorted(grouped.items()), start=1):
        patient_rows, patient_skipped = extract_patient_features(registered_dir, patient, sorted(patient_cases), args)
        rows.extend(patient_rows)
        skipped.extend(patient_skipped)
        print(
            f"patient {index}/{len(grouped)} {patient}: candidates={len(patient_rows)} skipped={len(patient_skipped)}",
            flush=True,
        )
    df = pd.DataFrame(rows)
    skipped_df = pd.DataFrame(skipped)
    if df.empty:
        raise RuntimeError("No candidates extracted.")
    if df["candidate_id"].duplicated().any():
        dupes = df.loc[df["candidate_id"].duplicated(), "candidate_id"].head().tolist()
        raise RuntimeError(f"Duplicate candidate_id values found: {dupes}")
    return df, skipped_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registered-dir", required=True, help="Registered (baseline-space) input directory")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--pred-threshold", type=float, default=0.5)
    parser.add_argument("--label-threshold", type=float, default=0.5)
    parser.add_argument("--connectivity", type=int, default=26, choices=(6, 18, 26))
    parser.add_argument("--shell-radius-mm", type=float, default=3.0)
    parser.add_argument("--limit-patients", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.registered_dir = Path(args.registered_dir)
    args.output_dir = Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    candidate_df, skipped_df = build_candidate_table(args)
    candidate_path = args.output_dir / "candidate_table.csv"
    skipped_path = args.output_dir / "skipped_timepoints.csv"
    summary_path = args.output_dir / "extract_candidates_summary.json"
    candidate_df.to_csv(candidate_path, index=False)
    skipped_df.to_csv(skipped_path, index=False)
    write_json(
        summary_path,
        {
            "created_at": datetime.now().isoformat(),
            "registered_dir": str(args.registered_dir),
            "output_dir": str(args.output_dir),
            "candidate_table": str(candidate_path),
            "skipped_timepoints": str(skipped_path),
            "patients": int(candidate_df["patient"].nunique()),
            "timepoints": int(candidate_df[["patient", "time_index"]].drop_duplicates().shape[0]),
            "candidates": int(len(candidate_df)),
            "pseudo_true_candidates": int((candidate_df["target"] == 1).sum()),
            "pseudo_false_positive_candidates": int((candidate_df["target"] == 0).sum()),
            "skipped": int(len(skipped_df)),
            "parameters": to_jsonable(vars(args)),
        },
    )
    print(
        f"Done. candidates={len(candidate_df)} patients={candidate_df['patient'].nunique()} output={candidate_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
