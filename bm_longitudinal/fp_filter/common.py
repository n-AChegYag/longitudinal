#!/usr/bin/env python3
"""Shared helpers for the candidate-level false-positive filter.

Expected input layout (output of the preprocessing steps)::

    <registered-dir>/<patient>/<patient>_<t>_to_time0_{prediction,mean_probability,label,t1ce,t1}.nii.gz
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial.distance import pdist

from ..utils import connectivity_structure, to_jsonable, write_json  # noqa: F401


PRED_RE = re.compile(r"^(?P<patient>.+)_(?P<time_index>\d+)_to_time0_prediction\.nii\.gz$")


def parse_prediction_path(path: Path) -> Tuple[str, int]:
    match = PRED_RE.match(path.name)
    if not match:
        raise ValueError(f"Cannot parse prediction filename: {path}")
    return match.group("patient"), int(match.group("time_index"))


def stem(patient: str, time_index: int) -> str:
    return f"{patient}_{int(time_index)}_to_time0"


def registered_path(registered_dir: Path, patient: str, time_index: int, kind: str) -> Path:
    suffix = {
        "prediction": "prediction",
        "probability": "mean_probability",
        "label": "label",
        "t1ce": "t1ce",
        "t1": "t1",
    }[kind]
    return registered_dir / patient / f"{stem(patient, time_index)}_{suffix}.nii.gz"


def filtered_prediction_path(filtered_dir: Path, patient: str, time_index: int) -> Path:
    return filtered_dir / patient / f"{stem(patient, time_index)}_prediction_fpfiltered.nii.gz"


def discover_prediction_cases(registered_dir: Path) -> Dict[Tuple[str, int], Path]:
    cases: Dict[Tuple[str, int], Path] = {}
    for path in sorted(registered_dir.rglob("*_to_time0_prediction.nii.gz")):
        if not PRED_RE.match(path.name):
            continue
        patient, time_index = parse_prediction_path(path)
        cases[(patient, time_index)] = path
    return dict(sorted(cases.items()))


def limit_cases_by_patient(
    cases: Dict[Tuple[str, int], Path],
    limit_patients: Optional[int],
) -> Dict[Tuple[str, int], Path]:
    if limit_patients is None:
        return cases
    patients = sorted({patient for patient, _ in cases})[: max(0, int(limit_patients))]
    selected = set(patients)
    return {key: path for key, path in cases.items() if key[0] in selected}


def read_image_array(path: Path, dtype: Optional[np.dtype] = None) -> Tuple[sitk.Image, np.ndarray]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return image, array


def same_geometry(a: sitk.Image, b: sitk.Image) -> bool:
    return (
        a.GetSize() == b.GetSize()
        and np.allclose(a.GetSpacing(), b.GetSpacing(), rtol=0, atol=1e-4)
        and np.allclose(a.GetOrigin(), b.GetOrigin(), rtol=0, atol=1e-3)
    )


def finite_stats(values: np.ndarray, prefix: str, quantiles: Sequence[int] = (10, 25, 50, 75, 90, 95)) -> Dict[str, float]:
    row: Dict[str, float] = {
        f"{prefix}_mean": np.nan,
        f"{prefix}_max": np.nan,
        f"{prefix}_min": np.nan,
        f"{prefix}_std": np.nan,
        f"{prefix}_sum": np.nan,
    }
    for q in quantiles:
        row[f"{prefix}_p{q}"] = np.nan
    clean = np.asarray(values)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return row
    row[f"{prefix}_mean"] = float(np.mean(clean))
    row[f"{prefix}_max"] = float(np.max(clean))
    row[f"{prefix}_min"] = float(np.min(clean))
    row[f"{prefix}_std"] = float(np.std(clean))
    row[f"{prefix}_sum"] = float(np.sum(clean))
    for q in quantiles:
        row[f"{prefix}_p{q}"] = float(np.percentile(clean, q))
    return row


def top_fraction_mean(values: np.ndarray, fraction: float = 0.10) -> float:
    clean = np.asarray(values)
    clean = clean[np.isfinite(clean)]
    if clean.size == 0:
        return np.nan
    count = max(1, int(math.ceil(clean.size * fraction)))
    return float(np.mean(np.partition(clean, -count)[-count:]))


def component_slices(coords_zyx: np.ndarray, shape: Sequence[int], pad_zyx: Sequence[int]) -> Tuple[slice, slice, slice]:
    mins = coords_zyx.min(axis=0)
    maxs = coords_zyx.max(axis=0)
    slices: List[slice] = []
    for axis, pad in enumerate(pad_zyx):
        start = max(0, int(mins[axis]) - int(pad))
        stop = min(int(shape[axis]), int(maxs[axis]) + int(pad) + 1)
        slices.append(slice(start, stop))
    return tuple(slices)  # type: ignore[return-value]


def local_component_mask(coords_zyx: np.ndarray, local_slice: Sequence[slice]) -> np.ndarray:
    shape = tuple(sl.stop - sl.start for sl in local_slice)
    mask = np.zeros(shape, dtype=bool)
    offsets = np.asarray([sl.start for sl in local_slice], dtype=np.int64)
    local_coords = coords_zyx - offsets
    mask[tuple(local_coords.T)] = True
    return mask


def local_shell_mask(local_component: np.ndarray, spacing_zyx: Sequence[float], radius_mm: float) -> np.ndarray:
    if not np.any(local_component):
        return np.zeros_like(local_component, dtype=bool)
    distances = ndi.distance_transform_edt(~local_component, sampling=spacing_zyx)
    return (distances <= float(radius_mm)) & (~local_component)


def shell_contrast_features(
    image_array: Optional[np.ndarray],
    local_slice: Sequence[slice],
    local_component: np.ndarray,
    spacing_zyx: Sequence[float],
    radius_mm: float,
    prefix: str,
) -> Dict[str, float]:
    keys = {
        f"{prefix}_component_mean": np.nan,
        f"{prefix}_component_median": np.nan,
        f"{prefix}_component_p90": np.nan,
        f"{prefix}_shell_median": np.nan,
        f"{prefix}_shell_iqr": np.nan,
        f"{prefix}_local_contrast": np.nan,
        f"{prefix}_local_contrast_z": np.nan,
        f"{prefix}_shell_voxels": 0,
    }
    if image_array is None:
        return keys
    local_image = image_array[tuple(local_slice)]
    shell = local_shell_mask(local_component, spacing_zyx, radius_mm)
    comp_values = local_image[local_component]
    shell_values = local_image[shell]
    comp_values = comp_values[np.isfinite(comp_values)]
    shell_values = shell_values[np.isfinite(shell_values)]
    if comp_values.size == 0 or shell_values.size == 0:
        return keys
    q25, shell_median, q75 = np.percentile(shell_values, [25, 50, 75])
    comp_mean = float(np.mean(comp_values))
    comp_median = float(np.median(comp_values))
    contrast = comp_median - float(shell_median)
    iqr = float(q75 - q25)
    scale = iqr / 1.349 if iqr > 0 else float(np.std(shell_values))
    keys.update(
        {
            f"{prefix}_component_mean": comp_mean,
            f"{prefix}_component_median": comp_median,
            f"{prefix}_component_p90": float(np.percentile(comp_values, 90)),
            f"{prefix}_shell_median": float(shell_median),
            f"{prefix}_shell_iqr": iqr,
            f"{prefix}_local_contrast": float(contrast),
            f"{prefix}_local_contrast_z": float(contrast / scale) if scale > 0 else np.nan,
            f"{prefix}_shell_voxels": int(shell_values.size),
        }
    )
    return keys


def bbox_and_shape_features(coords_zyx: np.ndarray, spacing_xyz: Sequence[float], voxel_volume_mm3: float) -> Dict[str, float]:
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    voxel_count = int(len(coords_zyx))
    volume_mm3 = float(voxel_count * voxel_volume_mm3)
    mins = coords_zyx.min(axis=0)
    maxs = coords_zyx.max(axis=0)
    shape_vox = (maxs - mins + 1).astype(np.float64)
    center_span_mm = np.maximum(shape_vox - 1.0, 0.0) * spacing_zyx
    bbox_size_mm = shape_vox * spacing_zyx
    bbox_diag = float(np.linalg.norm(center_span_mm))
    bbox_volume = float(np.prod(bbox_size_mm))
    equiv_diameter = float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0)) if volume_mm3 > 0 else 0.0
    diameter = exact_or_bbox_diameter(coords_zyx, spacing_zyx, bbox_diag)
    pca = pca_shape_features(coords_zyx, spacing_zyx)
    return {
        "voxel_count": voxel_count,
        "voxel_volume_mm3": float(voxel_volume_mm3),
        "volume_mm3": volume_mm3,
        "volume_ml": volume_mm3 / 1000.0,
        "equivalent_diameter_mm": equiv_diameter,
        "diameter_mm": diameter,
        "bbox_z_mm": float(bbox_size_mm[0]),
        "bbox_y_mm": float(bbox_size_mm[1]),
        "bbox_x_mm": float(bbox_size_mm[2]),
        "bbox_diagonal_mm": bbox_diag,
        "bbox_max_axis_extent_mm": float(center_span_mm.max()) if center_span_mm.size else 0.0,
        "bbox_fill_fraction": float(volume_mm3 / bbox_volume) if bbox_volume > 0 else np.nan,
        "num_slices_z": int(shape_vox[0]),
        **pca,
    }


def exact_or_bbox_diameter(coords_zyx: np.ndarray, spacing_zyx: np.ndarray, bbox_diagonal_mm: float) -> float:
    if len(coords_zyx) < 2:
        return 0.0
    if len(coords_zyx) <= 2000 and bbox_diagonal_mm <= 20.0:
        points = coords_zyx.astype(np.float64) * spacing_zyx[None, :]
        return float(pdist(points).max())
    return float(bbox_diagonal_mm)


def pca_shape_features(coords_zyx: np.ndarray, spacing_zyx: np.ndarray) -> Dict[str, float]:
    row = {
        "pca_axis1_mm": np.nan,
        "pca_axis2_mm": np.nan,
        "pca_axis3_mm": np.nan,
        "pca_elongation": np.nan,
        "pca_flatness": np.nan,
    }
    if len(coords_zyx) < 3:
        return row
    points = coords_zyx.astype(np.float64) * spacing_zyx[None, :]
    points -= points.mean(axis=0, keepdims=True)
    try:
        _, singular_values, _ = np.linalg.svd(points, full_matrices=False)
    except np.linalg.LinAlgError:
        return row
    axes = np.sort((2.0 * singular_values / math.sqrt(max(1, len(points) - 1))))[::-1]
    while len(axes) < 3:
        axes = np.append(axes, np.nan)
    row.update(
        {
            "pca_axis1_mm": float(axes[0]),
            "pca_axis2_mm": float(axes[1]),
            "pca_axis3_mm": float(axes[2]),
            "pca_elongation": float(axes[0] / axes[1]) if np.isfinite(axes[1]) and axes[1] > 0 else np.nan,
            "pca_flatness": float(axes[1] / axes[2]) if np.isfinite(axes[2]) and axes[2] > 0 else np.nan,
        }
    )
    return row


def centroid_features(coords_zyx: np.ndarray, shape_zyx: Sequence[int], spacing_xyz: Sequence[float]) -> Dict[str, float]:
    centroid_zyx = coords_zyx.mean(axis=0)
    spacing_zyx = np.asarray(spacing_xyz, dtype=np.float64)[::-1]
    physical_zyx = centroid_zyx * spacing_zyx
    shape = np.asarray(shape_zyx, dtype=np.float64)
    border_vox = np.minimum(centroid_zyx, np.maximum(shape - 1.0 - centroid_zyx, 0.0))
    return {
        "centroid_z_index": float(centroid_zyx[0]),
        "centroid_y_index": float(centroid_zyx[1]),
        "centroid_x_index": float(centroid_zyx[2]),
        "centroid_z_mm_approx": float(physical_zyx[0]),
        "centroid_y_mm_approx": float(physical_zyx[1]),
        "centroid_x_mm_approx": float(physical_zyx[2]),
        "loc_norm_z": float(centroid_zyx[0] / (shape[0] - 1.0)) if shape[0] > 1 else np.nan,
        "loc_norm_y": float(centroid_zyx[1] / (shape[1] - 1.0)) if shape[1] > 1 else np.nan,
        "loc_norm_x": float(centroid_zyx[2] / (shape[2] - 1.0)) if shape[2] > 1 else np.nan,
        "loc_min_image_border_distance_mm": float((border_vox * spacing_zyx).min()) if border_vox.size else np.nan,
    }


def numeric_feature_columns(df: pd.DataFrame, excluded: Iterable[str]) -> List[str]:
    excluded_set = set(excluded)
    cols: List[str] = []
    for col in df.columns:
        if col in excluded_set:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            cols.append(col)
    return cols


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, keep: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    keep = np.asarray(keep).astype(bool)
    positives = int((y_true == 1).sum())
    negatives = int((y_true == 0).sum())
    tp = int(((y_true == 1) & keep).sum())
    fp = int(((y_true == 0) & keep).sum())
    tn = int(((y_true == 0) & ~keep).sum())
    fn = int(((y_true == 1) & ~keep).sum())
    try:
        roc_auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) == 2 else np.nan
    except ValueError:
        roc_auc = np.nan
    try:
        average_precision = float(average_precision_score(y_true, scores)) if positives else np.nan
    except ValueError:
        average_precision = np.nan
    return {
        "candidates": int(len(y_true)),
        "positives": positives,
        "negatives": negatives,
        "tp_kept": tp,
        "fp_kept": fp,
        "tn_removed": tn,
        "fn_removed": fn,
        "precision": float(tp / (tp + fp)) if (tp + fp) else np.nan,
        "sensitivity": float(tp / positives) if positives else np.nan,
        "specificity": float(tn / negatives) if negatives else np.nan,
        "fp_removed": tn,
        "fp_removed_rate": float(tn / negatives) if negatives else np.nan,
        "true_removed_rate": float(fn / positives) if positives else np.nan,
        "roc_auc": roc_auc,
        "average_precision": average_precision,
    }


def choose_threshold_for_retention(y_true: np.ndarray, scores: np.ndarray, min_true_retention: float) -> Tuple[float, Dict[str, float]]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    valid = np.isfinite(scores)
    y_true = y_true[valid]
    scores = scores[valid]
    if y_true.size == 0 or not np.any(y_true == 1):
        return 0.0, {"sensitivity": np.nan, "fp_removed_rate": np.nan, "precision": np.nan}
    thresholds = np.unique(np.concatenate(([0.0], scores, [1.0 + 1e-9])))
    best_t = 0.0
    best: Dict[str, float] = {"sensitivity": -1.0, "fp_removed_rate": -1.0, "precision": -1.0}
    for threshold in thresholds:
        keep = scores >= threshold
        metrics = classification_metrics(y_true, scores, keep)
        sensitivity = metrics["sensitivity"]
        if np.isnan(sensitivity) or sensitivity < float(min_true_retention):
            continue
        if (
            metrics["fp_removed_rate"] > best["fp_removed_rate"]
            or (
                metrics["fp_removed_rate"] == best["fp_removed_rate"]
                and metrics["precision"] > best["precision"]
            )
            or (
                metrics["fp_removed_rate"] == best["fp_removed_rate"]
                and metrics["precision"] == best["precision"]
                and threshold > best_t
            )
        ):
            best_t = float(threshold)
            best = {
                "sensitivity": float(metrics["sensitivity"]),
                "fp_removed_rate": float(metrics["fp_removed_rate"]),
                "precision": float(metrics["precision"]),
            }
    if best["sensitivity"] < 0:
        return 0.0, {"sensitivity": 1.0, "fp_removed_rate": 0.0, "precision": np.nan}
    return best_t, best
