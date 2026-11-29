#!/usr/bin/env python3
"""Place segmentation masks and probability maps into baseline T1CE space.

Run this after ``register_to_baseline``. For each exam the binary prediction
and the mean probability map (both in the segmentation model's native space)
are mapped onto the patient's registered baseline T1CE grid:

* baseline exam: resampled onto the baseline T1CE grid (identity transform);
* follow-up exam: warped with the affine transform saved by
  ``register_to_baseline`` (the T1CE-to-baseline transform is reused, no new
  registration is run).

The binary mask uses nearest-neighbour interpolation (stored as uint8). The
probability map uses linear interpolation (kept as float).

Outputs (``<stem>`` = ``<patient>_<time_index>_to_time0``)::

    <registered-dir>/<patient>/<stem>_prediction.nii.gz
    <registered-dir>/<patient>/<stem>_mean_probability.nii.gz

The per-exam metadata JSON written by ``register_to_baseline`` is updated with
a ``prediction_warp`` entry.
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from ..manifest import Exam, filter_patients, group_by_patient, read_manifest
from ..utils import read_json, write_json

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **_kwargs):
        return iterable


LOGGER = logging.getLogger("warp_predictions_to_baseline")
PREDICTION_KIND = "prediction"
PROBABILITY_KIND = "mean_probability"


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def configure_runtime(threads: int) -> None:
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(max(1, int(threads)))


def registered_paths(root: Path, exam: Exam) -> Dict[str, Path]:
    patient_dir = root / exam.patient
    stem = exam.output_stem
    return {
        "metadata": patient_dir / f"{stem}.json",
        "t1ce": patient_dir / f"{stem}_t1ce.nii.gz",
        "prediction": patient_dir / f"{stem}_{PREDICTION_KIND}.nii.gz",
        "probability": patient_dir / f"{stem}_{PROBABILITY_KIND}.nii.gz",
        "affine": patient_dir / "transforms" / f"{stem}_affine.mat",
    }


def apply_image_to_fixed_space(
    fixed_path: Path,
    moving_path: Optional[Path],
    output_path: Path,
    transform_paths: Sequence[Path],
    interpolator: str,
    overwrite: bool,
    output_pixeltype: Optional[str] = None,
) -> Dict[str, object]:
    if moving_path is None or not moving_path.is_file():
        return {"status": "missing", "input_path": str(moving_path) if moving_path else None, "output_path": None}
    if output_path.exists() and not overwrite:
        return {"status": "existing", "input_path": str(moving_path), "output_path": str(output_path)}
    if not fixed_path.is_file():
        raise FileNotFoundError(f"Missing fixed image: {fixed_path}")

    import ants

    fixed = ants.image_read(str(fixed_path))
    moving = ants.image_read(str(moving_path))
    existing_transforms = [str(path) for path in transform_paths if path.is_file()]
    if existing_transforms:
        warped = ants.apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=existing_transforms,
            interpolator=interpolator,
        )
        transform_source = "reused_baseline_registration_transform"
    else:
        warped = ants.resample_image_to_target(image=moving, target=fixed, interp_type=interpolator)
        transform_source = "identity_resample_to_target"

    if output_pixeltype is not None:
        warped = warped.clone(output_pixeltype)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(warped, str(output_path))
    result = {
        "status": "written",
        "input_path": str(moving_path),
        "output_path": str(output_path),
        "interpolator": interpolator,
        "transform_source": transform_source,
    }
    if output_pixeltype is not None:
        result["output_pixeltype"] = output_pixeltype
    return result


def process_exam(exam: Exam, reference: Exam, registered_dir: Path, overwrite: bool) -> Dict[str, object]:
    paths = registered_paths(registered_dir, exam)
    fixed_path = registered_paths(registered_dir, reference)["t1ce"]
    base = {"patient": exam.patient, "time_index": exam.time_index, "study_id": exam.study_id}
    try:
        if exam.time_index == reference.time_index:
            transform_paths: List[Path] = []
        else:
            if not paths["affine"].is_file():
                raise FileNotFoundError(f"Missing baseline registration transform: {paths['affine']}")
            transform_paths = [paths["affine"]]

        prediction_result = apply_image_to_fixed_space(
            fixed_path=fixed_path,
            moving_path=exam.prediction_path,
            output_path=paths["prediction"],
            transform_paths=transform_paths,
            interpolator="nearestNeighbor",
            overwrite=overwrite,
            output_pixeltype="unsigned char",
        )
        probability_result = apply_image_to_fixed_space(
            fixed_path=fixed_path,
            moving_path=exam.probability_path,
            output_path=paths["probability"],
            transform_paths=transform_paths,
            interpolator="linear",
            overwrite=overwrite,
            output_pixeltype=None,
        )
        statuses = {prediction_result["status"], probability_result["status"]}
        if "missing" in statuses:
            status = "missing_input"
        elif statuses == {"existing"}:
            status = "skipped_existing"
        else:
            status = "success"
        result = {
            **base,
            "status": status,
            "fixed_path": str(fixed_path),
            "transform_paths": [str(path) for path in transform_paths],
            "outputs": {"prediction": prediction_result, "probability": probability_result},
        }
    except Exception as exc:
        result = {**base, "status": "failed", "error": str(exc)}

    metadata = read_json(paths["metadata"]) if paths["metadata"].is_file() else {}
    metadata["prediction_warp"] = {key: value for key, value in result.items() if key not in base}
    write_json(paths["metadata"], metadata)
    return result


def process_patient(
    patient: str,
    items: Sequence[Exam],
    registered_dir: Path,
    overwrite: bool,
    threads: int,
) -> List[Dict[str, object]]:
    configure_runtime(threads)
    items = sorted(items, key=lambda item: item.time_index)
    reference = items[0]
    return [process_exam(exam, reference, registered_dir, overwrite) for exam in items]


def write_manifest_csv(path: Path, results: Sequence[Dict[str, object]]) -> None:
    fieldnames = [
        "patient",
        "time_index",
        "status",
        "prediction_status",
        "prediction_output",
        "probability_status",
        "probability_output",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            outputs = result.get("outputs", {}) or {}
            prediction = outputs.get("prediction", {}) or {}
            probability = outputs.get("probability", {}) or {}
            writer.writerow(
                {
                    "patient": result.get("patient"),
                    "time_index": result.get("time_index"),
                    "status": result.get("status"),
                    "prediction_status": prediction.get("status"),
                    "prediction_output": prediction.get("output_path"),
                    "probability_status": probability.get("status"),
                    "probability_output": probability.get("output_path"),
                    "error": result.get("error"),
                }
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="Exam manifest CSV with prediction/probability columns")
    parser.add_argument("--registered-dir", required=True, help="Output directory of register_to_baseline")
    parser.add_argument("--patient-id", nargs="+", default=None, help="Optional patient filter")
    parser.add_argument("--workers", type=int, default=8, help="Patients processed concurrently")
    parser.add_argument("--threads", type=int, default=2, help="ITK/ANTs threads per worker")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    registered_dir = Path(args.registered_dir)
    exams = filter_patients(read_manifest(Path(args.manifest)), args.patient_id)
    grouped = group_by_patient(exams)

    results: List[Dict[str, object]] = []
    if max(1, int(args.workers)) == 1:
        for patient, items in tqdm(grouped.items(), total=len(grouped), desc="patients"):
            results.extend(process_patient(patient, items, registered_dir, args.overwrite, args.threads))
    else:
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {
                executor.submit(process_patient, patient, items, registered_dir, args.overwrite, args.threads): patient
                for patient, items in grouped.items()
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="patients"):
                patient = futures[future]
                try:
                    results.extend(future.result())
                except Exception as exc:
                    LOGGER.exception("Patient %s failed", patient)
                    results.append({"patient": patient, "status": "failed", "error": str(exc)})

    results.sort(key=lambda item: (str(item.get("patient", "")), int(item.get("time_index", -1) or 0)))
    status_counts: Dict[str, int] = {}
    for result in results:
        status_counts[str(result.get("status"))] = status_counts.get(str(result.get("status")), 0) + 1
    write_manifest_csv(registered_dir / "prediction_warp_manifest.csv", results)
    write_json(
        registered_dir / "prediction_warp_summary.json",
        {
            "created_at": datetime.now().isoformat(),
            "manifest": str(args.manifest),
            "registered_dir": str(registered_dir),
            "result_timepoints": len(results),
            "status_counts": status_counts,
        },
    )
    print(f"Done. patients={len(grouped)} timepoints={len(results)} status_counts={status_counts}", flush=True)


if __name__ == "__main__":
    main()
