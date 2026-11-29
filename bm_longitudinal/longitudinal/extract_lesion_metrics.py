#!/usr/bin/env python3
"""Extract lesion-level metrics from baseline-space masks.

Each 26-connected component of a mask is one lesion. The script accepts any of
the baseline-space mask types produced by the pipeline::

    <patient>_<t>_to_time0_prediction.nii.gz            # model output
    <patient>_<t>_to_time0_prediction_fpfiltered.nii.gz # after the FP filter
    <patient>_<t>_to_time0_label.nii.gz                 # reference mask

Per lesion: voxel count, volume, equivalent-sphere diameter, longest 3D
diameter (on boundary voxels), longest axial diameter, physical centroid,
bounding box and a coarse location label. Lesion ids are
``<patient>_t<tt>_L<nnn>``.

Outputs: ``<prefix>.csv`` (lesions), ``<prefix>_timepoints.csv`` (one row per
mask, including masks without lesions) and ``<prefix>_summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial.distance import pdist

from ..utils import connectivity_structure


MASK_RE = re.compile(
    r"^(?P<patient>.+)_(?P<time_index>\d+)_to_time0_"
    r"(?P<mask_kind>prediction|prediction_fpfiltered|label)\.nii\.gz$"
)


def parse_prediction_path(path: Path) -> Tuple[str, int]:
    match = MASK_RE.match(path.name)
    if not match:
        raise ValueError(f"Cannot parse mask filename: {path}")
    return match.group("patient"), int(match.group("time_index"))


def metadata_for_prediction(path: Path) -> Dict[str, object]:
    """Read ``<patient>_<t>_to_time0.json`` next to the mask, if present."""
    match = MASK_RE.match(path.name)
    if not match:
        return {}
    metadata_path = path.with_name(f"{match.group('patient')}_{int(match.group('time_index'))}_to_time0.json")
    if not metadata_path.is_file():
        return {}
    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def physical_points_from_zyx(image: sitk.Image, coords_zyx: np.ndarray) -> np.ndarray:
    if coords_zyx.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    indices_xyz = coords_zyx[:, ::-1].astype(np.float64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    return origin + (direction @ (indices_xyz * spacing).T).T


def image_center_physical(image: sitk.Image) -> np.ndarray:
    size = np.asarray(image.GetSize(), dtype=np.float64)
    continuous_index = (size - 1.0) / 2.0
    return np.asarray(image.TransformContinuousIndexToPhysicalPoint(continuous_index.tolist()), dtype=np.float64)


def bbox_physical(image: sitk.Image, slices: Tuple[slice, slice, slice]) -> Dict[str, float]:
    z_slice, y_slice, x_slice = slices
    z0, z1 = z_slice.start, z_slice.stop - 1
    y0, y1 = y_slice.start, y_slice.stop - 1
    x0, x1 = x_slice.start, x_slice.stop - 1
    corners_zyx = np.asarray(
        [
            [z, y, x]
            for z in (z0, z1)
            for y in (y0, y1)
            for x in (x0, x1)
        ],
        dtype=np.float64,
    )
    corners_xyz = physical_points_from_zyx(image, corners_zyx)
    mins = corners_xyz.min(axis=0)
    maxs = corners_xyz.max(axis=0)
    return {
        "bbox_x_min_mm": float(mins[0]),
        "bbox_y_min_mm": float(mins[1]),
        "bbox_z_min_mm": float(mins[2]),
        "bbox_x_max_mm": float(maxs[0]),
        "bbox_y_max_mm": float(maxs[1]),
        "bbox_z_max_mm": float(maxs[2]),
        "bbox_size_x_mm": float(maxs[0] - mins[0]),
        "bbox_size_y_mm": float(maxs[1] - mins[1]),
        "bbox_size_z_mm": float(maxs[2] - mins[2]),
    }


def coarse_location(centroid_xyz: np.ndarray, center_xyz: np.ndarray, midline_margin_mm: float) -> Dict[str, str]:
    def side(value: float, center: float, margin: float, positive: str, negative: str, middle: str) -> str:
        if value > center + margin:
            return positive
        if value < center - margin:
            return negative
        return middle

    lr = side(centroid_xyz[0], center_xyz[0], midline_margin_mm, "left_or_x_positive", "right_or_x_negative", "midline_x")
    ap = side(centroid_xyz[1], center_xyz[1], midline_margin_mm, "posterior_or_y_positive", "anterior_or_y_negative", "central_y")
    si = side(centroid_xyz[2], center_xyz[2], midline_margin_mm, "superior_or_z_positive", "inferior_or_z_negative", "central_z")
    return {
        "location_lr": lr,
        "location_ap": ap,
        "location_si": si,
        "location_label": f"{lr};{ap};{si}",
    }


def component_boundary(component_mask: np.ndarray, structure: np.ndarray) -> np.ndarray:
    if int(component_mask.sum()) <= 1:
        return component_mask
    eroded = ndi.binary_erosion(component_mask, structure=structure, border_value=0)
    boundary = component_mask & ~eroded
    return boundary if boundary.any() else component_mask


def longest_diameter_mm(points_xyz: np.ndarray, max_exact_points: int) -> Tuple[float, str]:
    point_count = len(points_xyz)
    if point_count < 2:
        return 0.0, "single_point"

    if point_count <= max_exact_points:
        return float(pdist(points_xyz).max()), "exact_pairwise"

    centroid = points_xyz.mean(axis=0)
    current_index = int(np.linalg.norm(points_xyz - centroid, axis=1).argmax())
    best_distance = 0.0
    for _ in range(12):
        distances = np.linalg.norm(points_xyz - points_xyz[current_index], axis=1)
        next_index = int(distances.argmax())
        if float(distances[next_index]) > best_distance:
            best_distance = float(distances[next_index])
        if next_index == current_index:
            break
        current_index = next_index
    return best_distance, f"farthest_point_approximation_n={point_count}"


def max_axial_diameter_mm(image: sitk.Image, coords_zyx: np.ndarray, max_exact_points: int) -> float:
    if len(coords_zyx) < 2:
        return 0.0
    best = 0.0
    for z_value in np.unique(coords_zyx[:, 0]):
        slice_coords = coords_zyx[coords_zyx[:, 0] == z_value]
        if len(slice_coords) < 2:
            continue
        if len(slice_coords) > max_exact_points:
            step = max(1, math.ceil(len(slice_coords) / max_exact_points))
            slice_coords = slice_coords[::step]
        points = physical_points_from_zyx(image, slice_coords)
        distances = pdist(points[:, :2])
        if len(distances):
            best = max(best, float(distances.max()))
    return best


def lesion_rows_for_mask(
    prediction_path: Path,
    threshold: float,
    connectivity: int,
    min_voxels: int,
    min_volume_mm3: float,
    max_exact_diameter_points: int,
    midline_margin_mm: float,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    patient, time_index = parse_prediction_path(prediction_path)
    metadata = metadata_for_prediction(prediction_path)
    image = sitk.ReadImage(str(prediction_path))
    array = sitk.GetArrayFromImage(image)
    binary = array > threshold
    structure = connectivity_structure(connectivity)
    labeled, component_count = ndi.label(binary, structure=structure)
    objects = ndi.find_objects(labeled)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    voxel_volume_mm3 = float(np.prod(spacing))
    center_xyz = image_center_physical(image)

    rows: List[Dict[str, object]] = []
    skipped_small = 0
    for component_label, slices in enumerate(objects, start=1):
        if slices is None:
            continue
        component_mask = labeled[slices] == component_label
        voxel_count = int(component_mask.sum())
        volume_mm3 = voxel_count * voxel_volume_mm3
        if voxel_count < min_voxels or volume_mm3 < min_volume_mm3:
            skipped_small += 1
            continue

        local_coords = np.argwhere(component_mask)
        z0, y0, x0 = slices[0].start, slices[1].start, slices[2].start
        coords_zyx = local_coords + np.asarray([z0, y0, x0], dtype=np.int64)
        points_xyz = physical_points_from_zyx(image, coords_zyx)
        centroid_index_zyx = coords_zyx.mean(axis=0)
        centroid_xyz = points_xyz.mean(axis=0)
        boundary_local = component_boundary(component_mask, structure)
        boundary_coords_zyx = np.argwhere(boundary_local) + np.asarray([z0, y0, x0], dtype=np.int64)
        boundary_points_xyz = physical_points_from_zyx(image, boundary_coords_zyx)
        longest_mm, longest_method = longest_diameter_mm(boundary_points_xyz, max_exact_diameter_points)
        axial_longest_mm = max_axial_diameter_mm(image, coords_zyx, max_exact_diameter_points)
        bbox = bbox_physical(image, slices)
        location = coarse_location(centroid_xyz, center_xyz, midline_margin_mm)
        lesion_id = f"{patient}_t{time_index:02d}_L{len(rows) + 1:03d}"

        rows.append(
            {
                "lesion_id": lesion_id,
                "patient": patient,
                "time_index": time_index,
                "study_id": metadata.get("study_id"),
                "date": metadata.get("date"),
                "time": metadata.get("time"),
                "component_label": component_label,
                "component_rank_in_timepoint": len(rows) + 1,
                "prediction_path": str(prediction_path),
                "threshold": threshold,
                "connectivity": connectivity,
                "voxel_count": voxel_count,
                "voxel_volume_mm3": voxel_volume_mm3,
                "volume_mm3": volume_mm3,
                "volume_ml": volume_mm3 / 1000.0,
                "equivalent_sphere_diameter_mm": float((6.0 * volume_mm3 / math.pi) ** (1.0 / 3.0)),
                "longest_diameter_3d_mm": longest_mm,
                "longest_diameter_method": longest_method,
                "longest_axial_diameter_mm": axial_longest_mm,
                "centroid_x_mm": float(centroid_xyz[0]),
                "centroid_y_mm": float(centroid_xyz[1]),
                "centroid_z_mm": float(centroid_xyz[2]),
                "centroid_index_x": float(centroid_index_zyx[2]),
                "centroid_index_y": float(centroid_index_zyx[1]),
                "centroid_index_z": float(centroid_index_zyx[0]),
                "image_center_x_mm": float(center_xyz[0]),
                "image_center_y_mm": float(center_xyz[1]),
                "image_center_z_mm": float(center_xyz[2]),
                "bbox_index_x_min": int(slices[2].start),
                "bbox_index_y_min": int(slices[1].start),
                "bbox_index_z_min": int(slices[0].start),
                "bbox_index_x_max": int(slices[2].stop - 1),
                "bbox_index_y_max": int(slices[1].stop - 1),
                "bbox_index_z_max": int(slices[0].stop - 1),
                "image_size_x": int(image.GetSize()[0]),
                "image_size_y": int(image.GetSize()[1]),
                "image_size_z": int(image.GetSize()[2]),
                "spacing_x_mm": float(spacing[0]),
                "spacing_y_mm": float(spacing[1]),
                "spacing_z_mm": float(spacing[2]),
                **bbox,
                **location,
            }
        )

    timepoint_summary = {
        "patient": patient,
        "time_index": time_index,
        "study_id": metadata.get("study_id"),
        "prediction_path": str(prediction_path),
        "threshold": threshold,
        "connectivity": connectivity,
        "raw_component_count": int(component_count),
        "kept_lesion_count": len(rows),
        "skipped_small_component_count": skipped_small,
        "total_prediction_voxels": int(binary.sum()),
        "total_prediction_volume_mm3": float(binary.sum() * voxel_volume_mm3),
        "image_size_x": int(image.GetSize()[0]),
        "image_size_y": int(image.GetSize()[1]),
        "image_size_z": int(image.GetSize()[2]),
    }
    return rows, timepoint_summary


def find_prediction_files(registered_dir: Path, mask_glob: str, limit: Optional[int]) -> List[Path]:
    paths = sorted(path for path in registered_dir.rglob(mask_glob) if MASK_RE.match(path.name))
    if limit is not None:
        paths = paths[: max(0, limit)]
    return paths


def write_outputs(
    output_dir: Path,
    output_prefix: str,
    lesion_rows: Sequence[Dict[str, object]],
    timepoint_rows: Sequence[Dict[str, object]],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    lesions_df = pd.DataFrame(lesion_rows)
    timepoints_df = pd.DataFrame(timepoint_rows)

    lesion_csv = output_dir / f"{output_prefix}.csv"
    timepoint_csv = output_dir / f"{output_prefix}_timepoints.csv"
    summary_path = output_dir / f"{output_prefix}_summary.json"

    lesions_df.to_csv(lesion_csv, index=False)
    timepoints_df.to_csv(timepoint_csv, index=False)
    patient_counts = lesions_df.groupby("patient").size().to_dict() if not lesions_df.empty else {}
    summary = {
        "created_at": datetime.now().isoformat(),
        "registered_dir": str(args.registered_dir),
        "output_dir": str(output_dir),
        "lesion_csv": str(lesion_csv),
        "timepoint_csv": str(timepoint_csv),
        "mask_glob": args.mask_glob,
        "threshold": args.threshold,
        "connectivity": args.connectivity,
        "min_voxels": args.min_voxels,
        "min_volume_mm3": args.min_volume_mm3,
        "prediction_files": len(timepoint_rows),
        "lesions": len(lesion_rows),
        "patients_with_lesions": len(patient_counts),
        "lesions_by_patient": {str(k): int(v) for k, v in patient_counts.items()},
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registered-dir", required=True, help="Directory searched recursively for masks")
    parser.add_argument("--output-dir", required=True, help="Directory for lesion metric tables")
    parser.add_argument("--output-prefix", default="prediction_lesion_metrics", help="Output file prefix")
    parser.add_argument(
        "--mask-glob",
        default="*_prediction.nii.gz",
        help="Mask glob: *_prediction.nii.gz, *_prediction_fpfiltered.nii.gz or *_label.nii.gz",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Prediction threshold for binary lesion mask")
    parser.add_argument("--connectivity", type=int, default=26, choices=(6, 18, 26), help="3D connected component connectivity")
    parser.add_argument("--min-voxels", type=int, default=1, help="Discard components smaller than this voxel count")
    parser.add_argument("--min-volume-mm3", type=float, default=0.0, help="Discard components smaller than this volume")
    parser.add_argument("--max-exact-diameter-points", type=int, default=5000, help="Exact pairwise diameter point cap")
    parser.add_argument("--midline-margin-mm", type=float, default=5.0, help="Margin for coarse location labels")
    parser.add_argument("--limit", type=int, default=None, help="Only process first N prediction files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.registered_dir = Path(args.registered_dir)
    args.output_dir = Path(args.output_dir)
    prediction_files = find_prediction_files(args.registered_dir, args.mask_glob, args.limit)
    if not prediction_files:
        raise FileNotFoundError(f"No prediction masks found under {args.registered_dir} with glob {args.mask_glob}")

    lesion_rows: List[Dict[str, object]] = []
    timepoint_rows: List[Dict[str, object]] = []
    for prediction_path in prediction_files:
        rows, timepoint_summary = lesion_rows_for_mask(
            prediction_path=prediction_path,
            threshold=args.threshold,
            connectivity=args.connectivity,
            min_voxels=max(1, args.min_voxels),
            min_volume_mm3=max(0.0, args.min_volume_mm3),
            max_exact_diameter_points=max(100, args.max_exact_diameter_points),
            midline_margin_mm=max(0.0, args.midline_margin_mm),
        )
        lesion_rows.extend(rows)
        timepoint_rows.append(timepoint_summary)
        print(
            f"{prediction_path.name}: lesions={timepoint_summary['kept_lesion_count']} "
            f"raw_components={timepoint_summary['raw_component_count']}",
            flush=True,
        )

    write_outputs(args.output_dir, args.output_prefix, lesion_rows, timepoint_rows, args)
    print(
        f"Done. prediction_files={len(timepoint_rows)} lesions={len(lesion_rows)} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
