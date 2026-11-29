#!/usr/bin/env python3
"""Match baseline lesions to follow-up lesions within each patient.

Both masks are already in the patient's baseline T1CE space. For each
baseline/follow-up pair the script builds a lesion graph:

1. Direct overlap: every pair of components sharing >= 1 voxel is linked
   (this captures one-to-one, split and merge relationships).
2. Distance fallback for components left unmatched by overlap: a pair is
   eligible when the volume ratio min/max >= 0.05 and at least one of
   centroid distance <= 15 mm, surface (nearest-neighbour) distance <= 5 mm,
   or follow-up centroid inside the baseline bounding box expanded by 10 mm
   holds. Eligible pairs are scored
   0.45*centroid_cost + 0.45*nearest_cost + 0.10*(1 - volume_ratio),
   where each distance cost is distance / threshold capped at 2 (the surface
   distance is only evaluated when the bounding boxes are <= 5 mm apart),
   and assigned one-to-one with the Hungarian algorithm.
3. Baseline lesions without any edge are labelled disappeared; follow-up
   lesions without any edge are labelled new.

Input: the lesion table written by ``extract_lesion_metrics``.
Outputs: ``<prefix>_edges.csv``, ``<prefix>_lesion_status.csv``,
``<prefix>_patient_summary.csv``, ``<prefix>_graph.json`` and
``<prefix>_summary.json``.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from ..utils import connectivity_structure


@dataclass
class ComponentCache:
    image: sitk.Image
    labeled: np.ndarray
    rows: pd.DataFrame
    connectivity: int
    threshold: float

    def component_mask(self, component_label: int) -> np.ndarray:
        return self.labeled == int(component_label)

    def component_coords_zyx(self, component_label: int) -> np.ndarray:
        return np.argwhere(self.component_mask(component_label))

    def surface_points_xyz(self, component_label: int, max_points: int) -> np.ndarray:
        mask = self.component_mask(component_label)
        if int(mask.sum()) == 0:
            return np.empty((0, 3), dtype=np.float64)
        structure = connectivity_structure(self.connectivity)
        if int(mask.sum()) > 1:
            boundary = mask & ~ndi.binary_erosion(mask, structure=structure, border_value=0)
            if boundary.any():
                mask = boundary
        coords = np.argwhere(mask)
        if len(coords) > max_points:
            step = max(1, int(np.ceil(len(coords) / max_points)))
            coords = coords[::step]
        return physical_points_from_zyx(self.image, coords)


def physical_points_from_zyx(image: sitk.Image, coords_zyx: np.ndarray) -> np.ndarray:
    if coords_zyx.size == 0:
        return np.empty((0, 3), dtype=np.float64)
    indices_xyz = coords_zyx[:, ::-1].astype(np.float64)
    spacing = np.asarray(image.GetSpacing(), dtype=np.float64)
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    return origin + (direction @ (indices_xyz * spacing).T).T


def read_lesion_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"patient": str})
    if df.empty:
        raise ValueError(f"Lesion table is empty: {path}")
    required = {
        "lesion_id",
        "patient",
        "time_index",
        "component_label",
        "prediction_path",
        "volume_mm3",
        "centroid_x_mm",
        "centroid_y_mm",
        "centroid_z_mm",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Lesion table missing required columns: {missing}")
    df = df.copy()
    df["time_index"] = df["time_index"].astype(int)
    df["component_label"] = df["component_label"].astype(int)
    return df


def load_component_cache(rows: pd.DataFrame, threshold: float, connectivity: int) -> ComponentCache:
    prediction_paths = sorted(set(str(path) for path in rows["prediction_path"]))
    if len(prediction_paths) != 1:
        raise ValueError(f"Expected one prediction path per timepoint, got {prediction_paths}")
    image = sitk.ReadImage(prediction_paths[0])
    array = sitk.GetArrayFromImage(image)
    labeled, _ = ndi.label(array > threshold, structure=connectivity_structure(connectivity))
    return ComponentCache(image=image, labeled=labeled, rows=rows, connectivity=connectivity, threshold=threshold)


def component_overlap_edges(
    pre_cache: ComponentCache,
    post_cache: ComponentCache,
    min_overlap_voxels: int,
) -> List[Dict[str, object]]:
    pre_labels = set(int(value) for value in pre_cache.rows["component_label"])
    post_labels = set(int(value) for value in post_cache.rows["component_label"])
    if pre_cache.labeled.shape != post_cache.labeled.shape:
        raise ValueError(f"Shape mismatch: pre={pre_cache.labeled.shape}, post={post_cache.labeled.shape}")

    mask = (pre_cache.labeled > 0) & (post_cache.labeled > 0)
    if not mask.any():
        return []

    factor = int(post_cache.labeled.max()) + 1
    encoded = pre_cache.labeled[mask].astype(np.int64) * factor + post_cache.labeled[mask].astype(np.int64)
    pair_ids, counts = np.unique(encoded, return_counts=True)
    voxel_volume = float(np.prod(pre_cache.image.GetSpacing()))
    edges: List[Dict[str, object]] = []
    for pair_id, overlap_voxels in zip(pair_ids, counts):
        pre_label = int(pair_id // factor)
        post_label = int(pair_id % factor)
        if pre_label not in pre_labels or post_label not in post_labels:
            continue
        if int(overlap_voxels) < min_overlap_voxels:
            continue
        edges.append(
            {
                "match_method": "overlap",
                "pre_component_label": pre_label,
                "post_component_label": post_label,
                "overlap_voxels": int(overlap_voxels),
                "overlap_volume_mm3": float(overlap_voxels * voxel_volume),
            }
        )
    return edges


def row_by_component(rows: pd.DataFrame, component_label: int) -> pd.Series:
    matched = rows.loc[rows["component_label"] == int(component_label)]
    if matched.empty:
        raise KeyError(component_label)
    return matched.iloc[0]


def centroid_xyz(row: pd.Series) -> np.ndarray:
    return np.asarray([row["centroid_x_mm"], row["centroid_y_mm"], row["centroid_z_mm"]], dtype=np.float64)


def volume_ratio(pre_row: pd.Series, post_row: pd.Series) -> float:
    pre_volume = float(pre_row["volume_mm3"])
    post_volume = float(post_row["volume_mm3"])
    if pre_volume <= 0 or post_volume <= 0:
        return 0.0
    return min(pre_volume, post_volume) / max(pre_volume, post_volume)


def centroid_in_expanded_bbox(pre_row: pd.Series, post_centroid: np.ndarray, margin_mm: float) -> bool:
    for axis, value in zip(("x", "y", "z"), post_centroid):
        min_value = float(pre_row[f"bbox_{axis}_min_mm"]) - margin_mm
        max_value = float(pre_row[f"bbox_{axis}_max_mm"]) + margin_mm
        if value < min_value or value > max_value:
            return False
    return True


def bbox_distance_mm(pre_row, post_row) -> float:
    squared = 0.0
    for axis in ("x", "y", "z"):
        pre_min = float(pre_row[f"bbox_{axis}_min_mm"])
        pre_max = float(pre_row[f"bbox_{axis}_max_mm"])
        post_min = float(post_row[f"bbox_{axis}_min_mm"])
        post_max = float(post_row[f"bbox_{axis}_max_mm"])
        if pre_max < post_min:
            gap = post_min - pre_max
        elif post_max < pre_min:
            gap = pre_min - post_max
        else:
            gap = 0.0
        squared += gap * gap
    return float(np.sqrt(squared))


def cached_surface_points(cache, component_label: int, max_points: int, storage: Dict[int, np.ndarray]) -> np.ndarray:
    label = int(component_label)
    if label not in storage:
        storage[label] = cache.surface_points_xyz(label, max_points=max_points)
    return storage[label]


def cached_nearest_neighbor_distance_mm(
    pre_cache,
    post_cache,
    pre_label: int,
    post_label: int,
    max_points: int,
    pre_surface_cache: Dict[int, np.ndarray],
    post_surface_cache: Dict[int, np.ndarray],
) -> float:
    pre_points = cached_surface_points(pre_cache, pre_label, max_points, pre_surface_cache)
    post_points = cached_surface_points(post_cache, post_label, max_points, post_surface_cache)
    if len(pre_points) == 0 or len(post_points) == 0:
        return float("inf")
    if len(pre_points) <= len(post_points):
        tree = cKDTree(post_points)
        distances, _ = tree.query(pre_points, k=1)
    else:
        tree = cKDTree(pre_points)
        distances, _ = tree.query(post_points, k=1)
    return float(np.min(distances))


def distance_candidate_edges_fast(
    pre_cache,
    post_cache,
    unmatched_pre: Set[int],
    unmatched_post: Set[int],
    args: argparse.Namespace,
) -> List[Dict[str, object]]:
    if not unmatched_pre or not unmatched_post:
        return []

    pre_labels = sorted(unmatched_pre)
    post_labels = sorted(unmatched_post)
    candidates: List[Dict[str, object]] = []
    costs = np.full((len(pre_labels), len(post_labels)), fill_value=1e6, dtype=np.float64)
    pre_surface_cache: Dict[int, np.ndarray] = {}
    post_surface_cache: Dict[int, np.ndarray] = {}

    for i, pre_label in enumerate(pre_labels):
        pre_row = row_by_component(pre_cache.rows, pre_label)
        pre_centroid = centroid_xyz(pre_row)
        for j, post_label in enumerate(post_labels):
            post_row = row_by_component(post_cache.rows, post_label)
            ratio = volume_ratio(pre_row, post_row)
            if ratio < args.min_volume_ratio:
                continue

            post_centroid = centroid_xyz(post_row)
            centroid_distance = float(np.linalg.norm(pre_centroid - post_centroid))
            in_box = centroid_in_expanded_bbox(pre_row, post_centroid, args.local_search_margin_mm)
            box_distance = bbox_distance_mm(pre_row, post_row)

            nearest_distance = float("inf")
            nearest_may_match = box_distance <= args.max_nearest_distance_mm
            if nearest_may_match:
                nearest_distance = cached_nearest_neighbor_distance_mm(
                    pre_cache,
                    post_cache,
                    pre_label,
                    post_label,
                    max_points=args.max_surface_points,
                    pre_surface_cache=pre_surface_cache,
                    post_surface_cache=post_surface_cache,
                )

            eligible = (
                centroid_distance <= args.max_centroid_distance_mm
                or nearest_distance <= args.max_nearest_distance_mm
                or in_box
            )
            if not eligible:
                continue

            centroid_cost = min(centroid_distance / max(args.max_centroid_distance_mm, 1e-6), 2.0)
            nearest_cost = min(nearest_distance / max(args.max_nearest_distance_mm, 1e-6), 2.0)
            volume_cost = 1.0 - ratio
            score = (
                args.centroid_weight * centroid_cost
                + args.nearest_weight * nearest_cost
                + args.volume_weight * volume_cost
            )
            method_parts = []
            if centroid_distance <= args.max_centroid_distance_mm:
                method_parts.append("centroid")
            if nearest_distance <= args.max_nearest_distance_mm:
                method_parts.append("nearest_neighbor")
            if in_box:
                method_parts.append("local_search_box")
            method = "+".join(method_parts) if method_parts else "distance"
            candidate = {
                "match_method": method,
                "pre_component_label": int(pre_label),
                "post_component_label": int(post_label),
                "overlap_voxels": 0,
                "overlap_volume_mm3": 0.0,
                "centroid_distance_mm": centroid_distance,
                "nearest_neighbor_distance_mm": nearest_distance,
                "volume_ratio": ratio,
                "local_search_box_hit": bool(in_box),
                "match_score": float(score),
            }
            candidates.append(candidate)
            costs[i, j] = score

    if args.allow_many_to_many_distance:
        return sorted(candidates, key=lambda item: item["match_score"])

    if not candidates:
        return []
    row_ind, col_ind = linear_sum_assignment(costs)
    candidate_by_pair = {
        (item["pre_component_label"], item["post_component_label"]): item
        for item in candidates
    }
    accepted: List[Dict[str, object]] = []
    for i, j in zip(row_ind, col_ind):
        if costs[i, j] >= 1e6:
            continue
        pair = (pre_labels[i], post_labels[j])
        accepted.append(candidate_by_pair[pair])
    return sorted(accepted, key=lambda item: item["match_score"])


def decorate_edges(
    edges: List[Dict[str, object]],
    pre_cache: ComponentCache,
    post_cache: ComponentCache,
    patient: str,
    followup_time_index: int,
) -> List[Dict[str, object]]:
    pre_degree: Dict[int, int] = {}
    post_degree: Dict[int, int] = {}
    for edge in edges:
        pre_degree[edge["pre_component_label"]] = pre_degree.get(edge["pre_component_label"], 0) + 1
        post_degree[edge["post_component_label"]] = post_degree.get(edge["post_component_label"], 0) + 1

    decorated = []
    for edge in edges:
        pre_label = edge["pre_component_label"]
        post_label = edge["post_component_label"]
        pre_row = row_by_component(pre_cache.rows, pre_label)
        post_row = row_by_component(post_cache.rows, post_label)
        pre_d = pre_degree[pre_label]
        post_d = post_degree[post_label]
        if pre_d > 1 and post_d > 1:
            relationship = "split_merge_complex"
        elif pre_d > 1:
            relationship = "split"
        elif post_d > 1:
            relationship = "merge"
        else:
            relationship = "matched"
        centroid_distance = edge.get("centroid_distance_mm")
        if centroid_distance is None:
            centroid_distance = float(np.linalg.norm(centroid_xyz(pre_row) - centroid_xyz(post_row)))
        ratio = edge.get("volume_ratio")
        if ratio is None:
            ratio = volume_ratio(pre_row, post_row)
        overlap_voxels = int(edge.get("overlap_voxels", 0))
        pre_voxels = int(pre_row.get("voxel_count", 0))
        post_voxels = int(post_row.get("voxel_count", 0))
        pre_overlap_fraction = overlap_voxels / pre_voxels if pre_voxels > 0 else 0.0
        post_overlap_fraction = overlap_voxels / post_voxels if post_voxels > 0 else 0.0
        overlap_dice = (2.0 * overlap_voxels / (pre_voxels + post_voxels)) if (pre_voxels + post_voxels) > 0 else 0.0
        decorated.append(
            {
                "patient": patient,
                "baseline_time_index": int(pre_row["time_index"]),
                "followup_time_index": followup_time_index,
                "pre_lesion_id": pre_row["lesion_id"],
                "post_lesion_id": post_row["lesion_id"],
                "pre_component_label": int(pre_label),
                "post_component_label": int(post_label),
                "relationship": relationship,
                "match_method": edge["match_method"],
                "overlap_voxels": overlap_voxels,
                "overlap_volume_mm3": float(edge.get("overlap_volume_mm3", 0.0)),
                "pre_overlap_fraction": float(pre_overlap_fraction),
                "post_overlap_fraction": float(post_overlap_fraction),
                "overlap_dice": float(overlap_dice),
                "centroid_distance_mm": float(centroid_distance),
                "nearest_neighbor_distance_mm": edge.get("nearest_neighbor_distance_mm"),
                "volume_ratio": float(ratio),
                "match_score": edge.get("match_score"),
                "pre_volume_mm3": float(pre_row["volume_mm3"]),
                "post_volume_mm3": float(post_row["volume_mm3"]),
                "pre_longest_diameter_3d_mm": pre_row.get("longest_diameter_3d_mm"),
                "post_longest_diameter_3d_mm": post_row.get("longest_diameter_3d_mm"),
            }
        )
    return decorated


def lesion_status_rows(
    decorated_edges: Sequence[Dict[str, object]],
    pre_rows: pd.DataFrame,
    post_rows: pd.DataFrame,
    patient: str,
    followup_time_index: int,
) -> List[Dict[str, object]]:
    pre_edges: Dict[str, List[Dict[str, object]]] = {}
    post_edges: Dict[str, List[Dict[str, object]]] = {}
    for edge in decorated_edges:
        pre_edges.setdefault(edge["pre_lesion_id"], []).append(edge)
        post_edges.setdefault(edge["post_lesion_id"], []).append(edge)

    rows: List[Dict[str, object]] = []
    for _, lesion in pre_rows.iterrows():
        lesion_id = lesion["lesion_id"]
        edges = pre_edges.get(lesion_id, [])
        if not edges:
            status = "disappeared_complete_radiographic_response"
            matched_ids = []
        elif len(edges) > 1:
            status = "split"
            matched_ids = [edge["post_lesion_id"] for edge in edges]
        elif edges[0]["relationship"] == "merge":
            status = "merged_into_followup_component"
            matched_ids = [edges[0]["post_lesion_id"]]
        else:
            status = "matched"
            matched_ids = [edges[0]["post_lesion_id"]]
        rows.append(
            {
                "patient": patient,
                "followup_time_index": followup_time_index,
                "lesion_role": "baseline",
                "lesion_id": lesion_id,
                "component_label": int(lesion["component_label"]),
                "status": status,
                "matched_lesion_ids": ";".join(matched_ids),
                "volume_mm3": float(lesion["volume_mm3"]),
                "longest_diameter_3d_mm": lesion.get("longest_diameter_3d_mm"),
            }
        )

    for _, lesion in post_rows.iterrows():
        lesion_id = lesion["lesion_id"]
        edges = post_edges.get(lesion_id, [])
        if not edges:
            status = "new_lesion_distant_brain_failure_candidate"
            matched_ids = []
        elif len(edges) > 1:
            status = "merge"
            matched_ids = [edge["pre_lesion_id"] for edge in edges]
        elif edges[0]["relationship"] == "split":
            status = "split_from_baseline_component"
            matched_ids = [edges[0]["pre_lesion_id"]]
        else:
            status = "matched"
            matched_ids = [edges[0]["pre_lesion_id"]]
        rows.append(
            {
                "patient": patient,
                "followup_time_index": followup_time_index,
                "lesion_role": "followup",
                "lesion_id": lesion_id,
                "component_label": int(lesion["component_label"]),
                "status": status,
                "matched_lesion_ids": ";".join(matched_ids),
                "volume_mm3": float(lesion["volume_mm3"]),
                "longest_diameter_3d_mm": lesion.get("longest_diameter_3d_mm"),
            }
        )
    return rows


def match_patient_followup_fast(patient: str, baseline_rows, followup_rows, args: argparse.Namespace):
    followup_time_index = int(followup_rows["time_index"].iloc[0])
    pre_cache = load_component_cache(baseline_rows, args.threshold, args.connectivity)
    post_cache = load_component_cache(followup_rows, args.threshold, args.connectivity)

    overlap_edges = component_overlap_edges(pre_cache, post_cache, args.min_overlap_voxels)
    matched_pre = {edge["pre_component_label"] for edge in overlap_edges}
    matched_post = {edge["post_component_label"] for edge in overlap_edges}
    all_pre = set(int(value) for value in baseline_rows["component_label"])
    all_post = set(int(value) for value in followup_rows["component_label"])

    distance_edges = distance_candidate_edges_fast(
        pre_cache=pre_cache,
        post_cache=post_cache,
        unmatched_pre=all_pre - matched_pre,
        unmatched_post=all_post - matched_post,
        args=args,
    )
    edges = decorate_edges(overlap_edges + distance_edges, pre_cache, post_cache, patient, followup_time_index)
    statuses = lesion_status_rows(edges, baseline_rows, followup_rows, patient, followup_time_index)
    summary = {
        "patient": patient,
        "baseline_time_index": int(baseline_rows["time_index"].iloc[0]),
        "followup_time_index": followup_time_index,
        "baseline_lesions": int(len(baseline_rows)),
        "followup_lesions": int(len(followup_rows)),
        "edges": int(len(edges)),
        "overlap_edges": int(sum(1 for edge in edges if edge["match_method"] == "overlap")),
        "distance_edges": int(sum(1 for edge in edges if edge["match_method"] != "overlap")),
        "disappeared_baseline_lesions": int(sum(1 for row in statuses if row["status"] == "disappeared_complete_radiographic_response")),
        "new_followup_lesions": int(sum(1 for row in statuses if row["status"] == "new_lesion_distant_brain_failure_candidate")),
        "split_edges": int(sum(1 for edge in edges if edge["relationship"] == "split")),
        "merge_edges": int(sum(1 for edge in edges if edge["relationship"] == "merge")),
    }
    return edges, statuses, summary


def match_one_patient(patient: str, patient_df, args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    all_edges: List[Dict[str, object]] = []
    all_statuses: List[Dict[str, object]] = []
    patient_summaries: List[Dict[str, object]] = []
    graph: Dict[str, object] = {}

    timepoints = sorted(patient_df["time_index"].unique())
    if len(timepoints) < 2:
        return all_edges, all_statuses, patient_summaries, graph

    baseline_time = int(timepoints[0])
    baseline_rows = patient_df[patient_df["time_index"] == baseline_time].copy()
    graph.setdefault(patient, {"baseline_time_index": baseline_time, "followups": {}})
    if baseline_rows.empty:
        for followup_time in timepoints[1:]:
            followup_rows = patient_df[patient_df["time_index"] == followup_time].copy()
            statuses = [
                {
                    "patient": patient,
                    "followup_time_index": int(followup_time),
                    "lesion_role": "followup",
                    "lesion_id": row["lesion_id"],
                    "component_label": int(row["component_label"]),
                    "status": "new_lesion_distant_brain_failure_candidate",
                    "matched_lesion_ids": "",
                    "volume_mm3": float(row["volume_mm3"]),
                    "longest_diameter_3d_mm": row.get("longest_diameter_3d_mm"),
                }
                for _, row in followup_rows.iterrows()
            ]
            all_statuses.extend(statuses)
            summary = {
                "patient": patient,
                "baseline_time_index": baseline_time,
                "followup_time_index": int(followup_time),
                "baseline_lesions": 0,
                "followup_lesions": int(len(followup_rows)),
                "edges": 0,
                "overlap_edges": 0,
                "distance_edges": 0,
                "disappeared_baseline_lesions": 0,
                "new_followup_lesions": int(len(followup_rows)),
                "split_edges": 0,
                "merge_edges": 0,
            }
            patient_summaries.append(summary)
            graph[patient]["followups"][str(int(followup_time))] = {
                "edges": [],
                "lesion_status": statuses,
                "summary": summary,
            }
        return all_edges, all_statuses, patient_summaries, graph

    for followup_time in timepoints[1:]:
        followup_rows = patient_df[patient_df["time_index"] == followup_time].copy()
        if followup_rows.empty:
            continue
        edges, statuses, summary = match_patient_followup_fast(patient, baseline_rows, followup_rows, args)
        all_edges.extend(edges)
        all_statuses.extend(statuses)
        patient_summaries.append(summary)
        graph[patient]["followups"][str(int(followup_time))] = {
            "edges": edges,
            "lesion_status": statuses,
            "summary": summary,
        }
    return all_edges, all_statuses, patient_summaries, graph


def run_matching_parallel(df, args: argparse.Namespace) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]], Dict[str, object]]:
    patients = sorted(df["patient"].unique())
    worker_count = max(1, int(args.workers))
    if worker_count == 1:
        results = [
            (patient, *match_one_patient(patient, df[df["patient"] == patient].copy(), args))
            for patient in patients
        ]
    else:
        results = []
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            futures = {
                executor.submit(match_one_patient, patient, df[df["patient"] == patient].copy(), args): patient
                for patient in patients
            }
            for future in as_completed(futures):
                patient = futures[future]
                results.append((patient, *future.result()))

    all_edges: List[Dict[str, object]] = []
    all_statuses: List[Dict[str, object]] = []
    patient_summaries: List[Dict[str, object]] = []
    graph: Dict[str, object] = {}
    for patient, edges, statuses, summaries, patient_graph in sorted(results, key=lambda item: item[0]):
        all_edges.extend(edges)
        all_statuses.extend(statuses)
        patient_summaries.extend(summaries)
        graph.update(patient_graph)
        for summary in summaries:
            print(
                f"{patient} t{summary['baseline_time_index']}->t{summary['followup_time_index']}: "
                f"edges={summary['edges']} disappeared={summary['disappeared_baseline_lesions']} "
                f"new={summary['new_followup_lesions']}",
                flush=True,
            )
    return all_edges, all_statuses, patient_summaries, graph


def write_outputs(
    output_dir: Path,
    output_prefix: str,
    edges: Sequence[Dict[str, object]],
    statuses: Sequence[Dict[str, object]],
    summaries: Sequence[Dict[str, object]],
    graph: Dict[str, object],
    args: argparse.Namespace,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    edges_df = pd.DataFrame(edges)
    statuses_df = pd.DataFrame(statuses)
    summaries_df = pd.DataFrame(summaries)

    edges_csv = output_dir / f"{output_prefix}_edges.csv"
    status_csv = output_dir / f"{output_prefix}_lesion_status.csv"
    summary_csv = output_dir / f"{output_prefix}_patient_summary.csv"
    graph_json = output_dir / f"{output_prefix}_graph.json"
    run_summary_json = output_dir / f"{output_prefix}_summary.json"

    edges_df.to_csv(edges_csv, index=False)
    statuses_df.to_csv(status_csv, index=False)
    summaries_df.to_csv(summary_csv, index=False)
    with graph_json.open("w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)

    run_summary = {
        "created_at": datetime.now().isoformat(),
        "lesion_table": str(args.lesion_table),
        "output_dir": str(output_dir),
        "edges_csv": str(edges_csv),
        "status_csv": str(status_csv),
        "patient_summary_csv": str(summary_csv),
        "graph_json": str(graph_json),
        "patients": len(graph),
        "edges": len(edges),
        "status_rows": len(statuses),
        "patient_followup_comparisons": len(summaries),
        "parameters": {
            "threshold": args.threshold,
            "connectivity": args.connectivity,
            "min_overlap_voxels": args.min_overlap_voxels,
            "max_centroid_distance_mm": args.max_centroid_distance_mm,
            "max_nearest_distance_mm": args.max_nearest_distance_mm,
            "local_search_margin_mm": args.local_search_margin_mm,
            "min_volume_ratio": args.min_volume_ratio,
        },
    }
    with run_summary_json.open("w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lesion-table", required=True, help="Lesion CSV from extract_lesion_metrics")
    parser.add_argument("--output-dir", required=True, help="Output directory")
    parser.add_argument("--output-prefix", default="prediction_lesion_matching", help="Output file prefix")
    parser.add_argument("--threshold", type=float, default=0.5, help="Mask threshold used for component reconstruction")
    parser.add_argument("--connectivity", type=int, default=26, choices=(6, 18, 26), help="Connected component connectivity")
    parser.add_argument("--min-overlap-voxels", type=int, default=1, help="Minimum voxel overlap for direct matching")
    parser.add_argument("--max-centroid-distance-mm", type=float, default=15.0, help="Centroid fallback threshold")
    parser.add_argument("--max-nearest-distance-mm", type=float, default=5.0, help="Nearest-neighbor fallback threshold")
    parser.add_argument("--local-search-margin-mm", type=float, default=10.0, help="Expanded baseline bbox margin")
    parser.add_argument("--min-volume-ratio", type=float, default=0.05, help="Minimum min(vol)/max(vol) for distance fallback")
    parser.add_argument("--max-surface-points", type=int, default=10000, help="Surface point cap for nearest-neighbor distance")
    parser.add_argument("--centroid-weight", type=float, default=0.45, help="Centroid term in fallback assignment score")
    parser.add_argument("--nearest-weight", type=float, default=0.45, help="Nearest-neighbor term in fallback assignment score")
    parser.add_argument("--volume-weight", type=float, default=0.10, help="Volume term in fallback assignment score")
    parser.add_argument("--workers", type=int, default=8, help="Parallel worker processes by patient")
    parser.add_argument(
        "--allow-many-to-many-distance",
        action="store_true",
        help="Keep all eligible no-overlap distance candidates instead of one-to-one Hungarian assignment.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.lesion_table = Path(args.lesion_table)
    args.output_dir = Path(args.output_dir)
    df = read_lesion_table(args.lesion_table)
    edges, statuses, summaries, graph = run_matching_parallel(df, args)
    write_outputs(args.output_dir, args.output_prefix, edges, statuses, summaries, graph, args)
    print(
        f"Done. patients={len(graph)} comparisons={len(summaries)} edges={len(edges)} "
        f"output_dir={args.output_dir}"
    )


if __name__ == "__main__":
    main()
