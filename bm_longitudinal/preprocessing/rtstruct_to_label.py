#!/usr/bin/env python3
"""Convert clinical RTSTRUCT contours into one binary reference mask per exam.

For each exam the reference mask is taken from:

1. the RTSTRUCT drawn on the T1CE series, if one converts successfully;
2. otherwise the RTSTRUCT drawn on the T1 series;
3. otherwise the exam is skipped and recorded in ``skipped_timepoints.json``.

All ROIs in the RTSTRUCT are rasterised with ``rt_utils`` and merged into a
single binary mask. Every SOPInstanceUID referenced by the RTSTRUCT must be
present in the paired MR series (``--allow-missing-referenced-sops`` relaxes
this). The mask is written in the geometry of the DICOM series and checked
against the size of the corresponding NIfTI image.

Input: a CSV with columns::

    patient_id,time_index,t1,t1ce,t1ce_dicom_dir,t1ce_rtstruct,t1_dicom_dir,t1_rtstruct

``t1`` / ``t1ce`` are the NIfTI images used downstream. ``*_dicom_dir`` points
at the DICOM series, and ``*_rtstruct`` at an RTSTRUCT file or a folder that
holds one. Several RTSTRUCT candidates can be separated by ``;``; they are
tried in order. Relative paths are resolved against the CSV location.

Output::

    <output-dir>/<patient>/<patient>_<time_index>_label.nii.gz
    <output-dir>/<patient>/<patient>_<time_index>.json
    <output-dir>/manifest.csv, summary.json, skipped_timepoints.json
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from ..manifest import read_rows, resolve_path
from ..utils import write_json

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **_kwargs):
        return iterable


LOGGER = logging.getLogger("rtstruct_to_label")
REQUIRED_COLUMNS = ("patient_id", "time_index", "t1", "t1ce")


@dataclass(frozen=True)
class ModalitySource:
    modality: str
    reference_path: Path
    dicom_dir: Optional[Path]
    rtstruct_candidates: Tuple[Path, ...]


@dataclass(frozen=True)
class LabelTask:
    patient: str
    time_index: int
    sources: Tuple[ModalitySource, ...]

    @property
    def output_stem(self) -> str:
        return f"{self.patient}_{self.time_index}"


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def split_candidates(raw: Optional[str], base_dir: Path) -> Tuple[Path, ...]:
    if raw is None:
        return ()
    paths = []
    for item in str(raw).split(";"):
        path = resolve_path(item, base_dir)
        if path is not None:
            paths.append(path)
    return tuple(paths)


def read_tasks(manifest_path: Path) -> List[LabelTask]:
    base_dir = Path(manifest_path).resolve().parent
    tasks: List[LabelTask] = []
    for row in read_rows(manifest_path, REQUIRED_COLUMNS):
        patient = row["patient_id"].strip()
        time_index = int(row["time_index"].strip())
        sources = []
        for modality in ("t1ce", "t1"):  # T1CE first, T1 as fallback
            sources.append(
                ModalitySource(
                    modality=modality,
                    reference_path=resolve_path(row[modality], base_dir),
                    dicom_dir=resolve_path(row.get(f"{modality}_dicom_dir"), base_dir),
                    rtstruct_candidates=split_candidates(row.get(f"{modality}_rtstruct"), base_dir),
                )
            )
        tasks.append(LabelTask(patient=patient, time_index=time_index, sources=tuple(sources)))
    return sorted(tasks, key=lambda item: (item.patient, item.time_index))


# ---------------------------------------------------------------------------
# DICOM / RTSTRUCT helpers
# ---------------------------------------------------------------------------


def find_dicom_dir(root: Path) -> Path:
    candidates: List[Tuple[Path, int]] = []
    for current_root, _dirnames, filenames in os.walk(root):
        dicom_count = sum(1 for filename in filenames if filename.lower().endswith(".dcm"))
        if dicom_count:
            candidates.append((Path(current_root), dicom_count))
    if not candidates:
        raise FileNotFoundError(f"No DICOM directory found under {root}")
    candidates.sort(key=lambda item: item[1], reverse=True)
    return candidates[0][0]


def find_single_rt_file(path: Path) -> Path:
    if path.is_file():
        return path
    rt_files = sorted(path.rglob("*.dcm"))
    if not rt_files:
        raise FileNotFoundError(f"No RTSTRUCT DICOM file found under {path}")
    if len(rt_files) > 1:
        LOGGER.warning("Found multiple RT DICOM files under %s; using %s", path, rt_files[0])
    return rt_files[0]


def read_image_series(image_dir: Path):
    import SimpleITK as sitk

    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(str(image_dir))
    if not dicom_names:
        raise FileNotFoundError(f"No readable DICOM series found in {image_dir}")
    reader.SetFileNames(dicom_names)
    return reader.Execute()


def read_rtstruct_referenced_sop_instance_uids(rt_file: Path) -> List[str]:
    import pydicom

    dataset = pydicom.dcmread(str(rt_file), stop_before_pixels=True)
    referenced_uids = set()
    for referenced_frame in getattr(dataset, "ReferencedFrameOfReferenceSequence", []):
        for referenced_study in getattr(referenced_frame, "RTReferencedStudySequence", []):
            for referenced_series in getattr(referenced_study, "RTReferencedSeriesSequence", []):
                for contour_image in getattr(referenced_series, "ContourImageSequence", []):
                    sop_uid = getattr(contour_image, "ReferencedSOPInstanceUID", None)
                    if sop_uid:
                        referenced_uids.add(str(sop_uid))
    return sorted(referenced_uids)


def read_series_sop_instance_uids(image_dir: Path) -> List[str]:
    import pydicom

    sop_uids = set()
    for dcm_path in sorted(image_dir.rglob("*.dcm")):
        dataset = pydicom.dcmread(str(dcm_path), stop_before_pixels=True)
        sop_uid = getattr(dataset, "SOPInstanceUID", None)
        if sop_uid:
            sop_uids.add(str(sop_uid))
    return sorted(sop_uids)


def build_union_mask(image_dir: Path, rt_file: Path) -> Tuple[object, List[str], Dict[str, str], int]:
    """Rasterise every ROI of the RTSTRUCT and return their union."""
    import numpy as np
    from rt_utils import RTStructBuilder

    rtstruct = RTStructBuilder.create_from(
        dicom_series_path=str(image_dir),
        rt_struct_path=str(rt_file),
    )
    roi_names = rtstruct.get_roi_names()
    if not roi_names:
        raise RuntimeError(f"No ROI found in RTSTRUCT: {rt_file}")

    union_mask = None
    used_rois: List[str] = []
    failed_rois: Dict[str, str] = {}
    for roi_name in roi_names:
        try:
            roi_mask = rtstruct.get_roi_mask_by_name(roi_name)
        except Exception as exc:  # pragma: no cover - data-dependent
            failed_rois[roi_name] = str(exc)
            continue
        roi_mask = roi_mask.astype(np.uint8)
        union_mask = roi_mask if union_mask is None else np.logical_or(union_mask, roi_mask).astype(np.uint8)
        used_rois.append(roi_name)

    if union_mask is None:
        raise RuntimeError(f"All ROIs failed to rasterize for {rt_file}")
    return union_mask, used_rois, failed_rois, int(union_mask.sum())


def save_mask_nifti(mask_xyz, reference_image, output_path: Path) -> None:
    import numpy as np
    import SimpleITK as sitk

    # rt_utils returns masks as (rows, columns, slices) = (y, x, z).
    expected_mask_shape = (
        int(reference_image.GetSize()[1]),
        int(reference_image.GetSize()[0]),
        int(reference_image.GetSize()[2]),
    )
    if tuple(mask_xyz.shape) != expected_mask_shape:
        raise ValueError(
            "Unexpected RTSTRUCT mask shape. "
            f"Got {tuple(mask_xyz.shape)}, expected {expected_mask_shape}."
        )
    mask_zyx = np.transpose(mask_xyz, (2, 0, 1)).astype(np.uint8)
    sitk_mask = sitk.GetImageFromArray(mask_zyx)
    sitk_mask.CopyInformation(reference_image)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(sitk_mask, str(output_path), True)


def image_metadata(path: Path) -> Dict[str, object]:
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    return {
        "size": list(image.GetSize()),
        "spacing": list(image.GetSpacing()),
        "origin": list(image.GetOrigin()),
        "direction": list(image.GetDirection()),
    }


def count_nonzero_voxels(path: Path) -> int:
    import numpy as np
    import SimpleITK as sitk

    image = sitk.ReadImage(str(path))
    return int(np.count_nonzero(sitk.GetArrayViewFromImage(image)))


def assert_compatible_label(label_path: Path, reference_path: Path) -> Dict[str, object]:
    label_meta = image_metadata(label_path)
    reference_meta = image_metadata(reference_path)
    if label_meta["size"] != reference_meta["size"]:
        raise ValueError(
            "Label/reference size mismatch: "
            f"label={label_meta['size']} reference={reference_meta['size']}"
        )
    return {
        "label_size": label_meta["size"],
        "label_spacing": label_meta["spacing"],
        "reference_size": reference_meta["size"],
        "reference_spacing": reference_meta["spacing"],
    }


def convert_rtstruct_to_label(
    rt_path: Path,
    dicom_dir: Path,
    reference_path: Path,
    output_path: Path,
    overwrite: bool,
    allow_missing_referenced_sops: int,
) -> Dict[str, object]:
    if output_path.exists() and not overwrite:
        return {
            "status": "success",
            "source": "existing_output",
            "output_path": str(output_path),
            "tumor_voxel_count": count_nonzero_voxels(output_path),
            "validation": assert_compatible_label(output_path, reference_path),
        }

    rt_file = find_single_rt_file(rt_path)
    image_dir = find_dicom_dir(dicom_dir)

    referenced_sop_uids = set(read_rtstruct_referenced_sop_instance_uids(rt_file))
    candidate_sop_uids = set(read_series_sop_instance_uids(image_dir))
    missing_sop_count = len(referenced_sop_uids - candidate_sop_uids)
    if referenced_sop_uids and missing_sop_count > allow_missing_referenced_sops:
        raise RuntimeError(
            "Referenced SOPInstanceUIDs are not fully contained in candidate series "
            f"(missing {missing_sop_count} of {len(referenced_sop_uids)})"
        )

    reference_image = read_image_series(image_dir)
    mask_xyz, roi_names, failed_rois, voxel_count = build_union_mask(image_dir, rt_file)
    save_mask_nifti(mask_xyz, reference_image, output_path)
    validation = assert_compatible_label(output_path, reference_path)
    return {
        "status": "success",
        "source": "rtstruct_conversion",
        "output_path": str(output_path),
        "roi_count": len(roi_names),
        "failed_roi_count": len(failed_rois),
        "tumor_voxel_count": voxel_count,
        "referenced_sop_uid_count": len(referenced_sop_uids),
        "missing_referenced_sop_uid_count": missing_sop_count,
        "validation": validation,
    }


def modality_attempts(
    source: ModalitySource,
    output_path: Path,
    overwrite: bool,
    allow_missing_referenced_sops: int,
) -> Iterator[Dict[str, object]]:
    if not source.rtstruct_candidates or source.dicom_dir is None:
        yield {
            "status": "failed",
            "modality": source.modality,
            "source": "rtstruct_scan",
            "error": "no_rtstruct_candidate",
        }
        return

    for rt_path in source.rtstruct_candidates:
        try:
            result = convert_rtstruct_to_label(
                rt_path=rt_path,
                dicom_dir=source.dicom_dir,
                reference_path=source.reference_path,
                output_path=output_path,
                overwrite=overwrite,
                allow_missing_referenced_sops=allow_missing_referenced_sops,
            )
            yield {"modality": source.modality, **result}
            return
        except Exception as exc:
            yield {
                "status": "failed",
                "modality": source.modality,
                "source": "rtstruct_conversion",
                "rtstruct": str(rt_path),
                "error": str(exc),
            }


def process_task(
    task: LabelTask,
    output_dir: Path,
    overwrite: bool,
    allow_missing_referenced_sops: int,
) -> Dict[str, object]:
    output_path = output_dir / task.patient / f"{task.output_stem}_label.nii.gz"
    metadata_path = output_dir / task.patient / f"{task.output_stem}.json"
    all_attempts: List[Dict[str, object]] = []

    for source in task.sources:
        for attempt in modality_attempts(source, output_path, overwrite, allow_missing_referenced_sops):
            all_attempts.append(attempt)
            if attempt["status"] == "success":
                result = {
                    "patient": task.patient,
                    "time_index": task.time_index,
                    "status": "success",
                    "selected_modality": source.modality,
                    "reference_image_path": str(source.reference_path),
                    "output_path": str(output_path),
                    "source": attempt.get("source"),
                    "tumor_voxel_count": attempt.get("tumor_voxel_count"),
                    "attempts": all_attempts,
                }
                write_json(metadata_path, result)
                return result

    result = {
        "patient": task.patient,
        "time_index": task.time_index,
        "status": "skipped",
        "reason": "missing_t1ce_and_t1_label",
        "output_path": None,
        "attempts": all_attempts,
    }
    write_json(metadata_path, result)
    return result


def write_manifest_csv(path: Path, results: Sequence[Dict[str, object]]) -> None:
    fieldnames = [
        "patient",
        "time_index",
        "status",
        "selected_modality",
        "source",
        "output_path",
        "reference_image_path",
        "tumor_voxel_count",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result.get(field) for field in fieldnames})


def write_reports(output_dir: Path, manifest_path: Path, results: Sequence[Dict[str, object]]) -> None:
    success = [item for item in results if item["status"] == "success"]
    skipped = [item for item in results if item["status"] != "success"]
    selected_modality_counts: Dict[str, int] = {}
    patient_counts: Dict[str, int] = {}
    for item in success:
        modality = str(item.get("selected_modality"))
        selected_modality_counts[modality] = selected_modality_counts.get(modality, 0) + 1
        patient = str(item["patient"])
        patient_counts[patient] = patient_counts.get(patient, 0) + 1
    summary = {
        "timestamp": datetime.now().isoformat(),
        "manifest": str(manifest_path),
        "output_dir": str(output_dir),
        "requested_timepoints": len(results),
        "success": len(success),
        "skipped": len(skipped),
        "selected_modality_counts": selected_modality_counts,
        "patients_with_labels": len(patient_counts),
        "longitudinal_patients_with_labels": sum(1 for count in patient_counts.values() if count > 1),
    }
    write_json(output_dir / "summary.json", summary)
    write_manifest_csv(output_dir / "manifest.csv", results)
    write_json(output_dir / "skipped_timepoints.json", skipped)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="CSV listing exams, NIfTI images, DICOM series and RTSTRUCTs")
    parser.add_argument("--output-dir", required=True, help="Output directory for one label per exam")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing label files")
    parser.add_argument(
        "--allow-missing-referenced-sops",
        type=int,
        default=0,
        help="Allow up to N referenced SOPInstanceUIDs that are absent from the MR series (default 0).",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    manifest_path = Path(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = read_tasks(manifest_path)
    results: List[Dict[str, object]] = []
    for task in tqdm(tasks, desc="RTSTRUCT -> label", unit="exam"):
        result = process_task(
            task=task,
            output_dir=output_dir,
            overwrite=args.overwrite,
            allow_missing_referenced_sops=max(0, args.allow_missing_referenced_sops),
        )
        results.append(result)
        if result["status"] == "success":
            LOGGER.info("Saved %s t%s modality=%s", result["patient"], result["time_index"], result["selected_modality"])
        else:
            LOGGER.warning("Skipped %s t%s reason=%s", result["patient"], result["time_index"], result.get("reason"))

    write_reports(output_dir, manifest_path, results)
    success_count = sum(1 for item in results if item["status"] == "success")
    t1ce_count = sum(1 for item in results if item.get("selected_modality") == "t1ce")
    t1_count = sum(1 for item in results if item.get("selected_modality") == "t1")
    print(
        f"Done. timepoints={len(results)} success={success_count} skipped={len(results) - success_count} "
        f"t1ce={t1ce_count} t1_fallback={t1_count} output_dir={output_dir}"
    )


if __name__ == "__main__":
    main()
