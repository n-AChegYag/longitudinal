#!/usr/bin/env python3
"""Affine-register every follow-up exam to the patient's baseline T1CE.

For each patient the exam with the smallest ``time_index`` is the fixed
reference. Each later T1CE is registered to it with ANTsPy
(``type_of_transform="AffineFast"``, fixed random seed). The forward transform
is saved and applied to the paired T1 image (linear interpolation) and to the
reference lesion mask (nearest neighbour, stored as uint8). Baseline images are
copied unchanged; the baseline mask is only cast to uint8.

Segmentation outputs are warped afterwards with
``bm_longitudinal.preprocessing.warp_predictions_to_baseline``, which reuses
the transforms written here.

Output layout (``<stem>`` = ``<patient>_<time_index>_to_time0``)::

    <output-dir>/<patient>/<stem>_t1ce.nii.gz
    <output-dir>/<patient>/<stem>_t1.nii.gz
    <output-dir>/<patient>/<stem>_label.nii.gz
    <output-dir>/<patient>/<stem>.json                 # metadata (study_id, date, transform)
    <output-dir>/<patient>/transforms/<stem>_affine.mat # follow-up exams only
"""

from __future__ import annotations

import argparse
import csv
import logging
import os
import shutil
import tempfile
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


LOGGER = logging.getLogger("register_to_baseline")
DEFAULT_RANDOM_SEED = 260609


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )


def configure_runtime(temp_dir: Path, threads: int) -> None:
    mpl_cache = temp_dir / "matplotlib"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = str(max(1, threads))


def output_paths(output_dir: Path, exam: Exam) -> Dict[str, Path]:
    patient_dir = output_dir / exam.patient
    transform_dir = patient_dir / "transforms"
    stem = exam.output_stem
    return {
        "patient_dir": patient_dir,
        "transform_dir": transform_dir,
        "t1ce": patient_dir / f"{stem}_t1ce.nii.gz",
        "t1": patient_dir / f"{stem}_t1.nii.gz",
        "label": patient_dir / f"{stem}_label.nii.gz",
        "metadata": patient_dir / f"{stem}.json",
        "affine": transform_dir / f"{stem}_affine.mat",
    }


def exam_metadata(exam: Exam) -> Dict[str, object]:
    return {
        "patient": exam.patient,
        "time_index": exam.time_index,
        "study_id": exam.study_id,
        "date": exam.date,
    }


def copy_required(src: Path, dst: Path, overwrite: bool) -> str:
    if not src.is_file():
        raise FileNotFoundError(f"Missing required input: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return "existing"
    shutil.copy2(src, dst)
    return "written"


def copy_optional(
    src: Optional[Path],
    dst: Path,
    overwrite: bool,
    output_pixeltype: Optional[str] = None,
) -> Dict[str, object]:
    if src is None:
        return {"status": "missing", "input_path": None, "output_path": None}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and not overwrite:
        return {"status": "existing", "input_path": str(src), "output_path": str(dst)}
    if output_pixeltype is not None:
        import ants

        image = ants.image_read(str(src))
        ants.image_write(image.clone(output_pixeltype), str(dst))
        return {
            "status": "written",
            "input_path": str(src),
            "output_path": str(dst),
            "output_pixeltype": output_pixeltype,
        }
    shutil.copy2(src, dst)
    return {"status": "written", "input_path": str(src), "output_path": str(dst)}


def image_summary(path: Path) -> Dict[str, object]:
    import ants

    image = ants.image_read(str(path))
    return {
        "shape": list(image.shape),
        "spacing": [float(value) for value in image.spacing],
        "origin": [float(value) for value in image.origin],
        "pixeltype": image.pixeltype,
    }


def already_done(paths: Dict[str, Path], overwrite: bool) -> Optional[Dict[str, object]]:
    if overwrite or not paths["metadata"].is_file():
        return None
    try:
        payload = read_json(paths["metadata"])
    except Exception:
        return None
    if payload.get("status") not in {"success", "reference"}:
        return None
    if paths["t1ce"].is_file() and paths["t1"].is_file():
        payload["status"] = "skipped_existing"
        return payload
    return None


def process_reference(exam: Exam, output_dir: Path, overwrite: bool) -> Dict[str, object]:
    paths = output_paths(output_dir, exam)
    existing = already_done(paths, overwrite)
    if existing is not None:
        return existing

    t1ce_status = copy_required(exam.t1ce_path, paths["t1ce"], overwrite)
    t1_status = copy_required(exam.t1_path, paths["t1"], overwrite)
    label_result = copy_optional(exam.label_path, paths["label"], overwrite, output_pixeltype="unsigned char")

    result = {
        "status": "reference",
        **exam_metadata(exam),
        "fixed_reference_study_id": exam.study_id,
        "transform_type": "identity",
        "transform_path": None,
        "outputs": {
            "t1ce": str(paths["t1ce"]),
            "t1": str(paths["t1"]),
            "label": label_result,
        },
        "write_status": {"t1ce": t1ce_status, "t1": t1_status},
        "fixed_image_summary": image_summary(paths["t1ce"]),
    }
    write_json(paths["metadata"], result)
    return result


def apply_transform(
    fixed_image,
    moving_path: Optional[Path],
    output_path: Path,
    transform_list: Sequence[str],
    interpolator: str,
    overwrite: bool,
    output_pixeltype: Optional[str] = None,
) -> Dict[str, object]:
    if moving_path is None:
        return {"status": "missing", "input_path": None, "output_path": None}
    if output_path.exists() and not overwrite:
        return {"status": "existing", "input_path": str(moving_path), "output_path": str(output_path)}

    import ants

    moving_image = ants.image_read(str(moving_path))
    warped = ants.apply_transforms(
        fixed=fixed_image,
        moving=moving_image,
        transformlist=list(transform_list),
        interpolator=interpolator,
    )
    if output_pixeltype is not None:
        warped = warped.clone(output_pixeltype)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ants.image_write(warped, str(output_path))
    result = {"status": "written", "input_path": str(moving_path), "output_path": str(output_path)}
    if output_pixeltype is not None:
        result["output_pixeltype"] = output_pixeltype
    return result


def copy_transform_files(transform_list: Sequence[str], affine_output: Path, overwrite: bool) -> List[str]:
    affine_output.parent.mkdir(parents=True, exist_ok=True)
    copied: List[str] = []
    if len(transform_list) == 1:
        if overwrite or not affine_output.exists():
            shutil.copy2(transform_list[0], affine_output)
        copied.append(str(affine_output))
        return copied
    stem = affine_output.with_suffix("")
    for index, transform_path in enumerate(transform_list):
        source = Path(transform_path)
        destination = stem.parent / f"{stem.name}_{index}_{source.name}"
        if overwrite or not destination.exists():
            shutil.copy2(source, destination)
        copied.append(str(destination))
    return copied


def register_exam(
    fixed_reference: Exam,
    moving: Exam,
    output_dir: Path,
    temp_dir: Path,
    overwrite: bool,
    transform_type: str,
    threads: int,
    random_seed: Optional[int],
    keep_temp: bool,
    verbose_ants: bool,
) -> Dict[str, object]:
    import ants

    paths = output_paths(output_dir, moving)
    existing = already_done(paths, overwrite)
    if existing is not None:
        return existing

    case_tmp = Path(tempfile.mkdtemp(prefix=f"reg_{moving.patient}_{moving.time_index}_", dir=str(temp_dir)))
    try:
        fixed_image = ants.image_read(str(fixed_reference.t1ce_path))
        moving_t1ce = ants.image_read(str(moving.t1ce_path))
        registration_kwargs = {
            "fixed": fixed_image,
            "moving": moving_t1ce,
            "type_of_transform": transform_type,
            "outprefix": str(case_tmp / f"{moving.output_stem}_"),
            "verbose": verbose_ants,
        }
        if random_seed is not None:
            registration_kwargs["random_seed"] = int(random_seed)

        tx = ants.registration(**registration_kwargs)
        transform_list = tx["fwdtransforms"]
        copied_transforms = copy_transform_files(transform_list, paths["affine"], overwrite)

        paths["patient_dir"].mkdir(parents=True, exist_ok=True)
        ants.image_write(tx["warpedmovout"], str(paths["t1ce"]))
        t1_result = apply_transform(
            fixed_image=fixed_image,
            moving_path=moving.t1_path,
            output_path=paths["t1"],
            transform_list=transform_list,
            interpolator="linear",
            overwrite=overwrite,
        )
        label_result = apply_transform(
            fixed_image=fixed_image,
            moving_path=moving.label_path,
            output_path=paths["label"],
            transform_list=transform_list,
            interpolator="nearestNeighbor",
            overwrite=overwrite,
            output_pixeltype="unsigned char",
        )
        result = {
            "status": "success",
            **exam_metadata(moving),
            "fixed_reference_study_id": fixed_reference.study_id,
            "fixed_reference_time_index": fixed_reference.time_index,
            "transform_type": transform_type,
            "threads": threads,
            "random_seed": random_seed,
            "transform_path": copied_transforms[0] if copied_transforms else None,
            "transform_paths": copied_transforms,
            "outputs": {
                "t1ce": str(paths["t1ce"]),
                "t1": t1_result,
                "label": label_result,
            },
            "fixed_image_summary": image_summary(paths["t1ce"]),
        }
        write_json(paths["metadata"], result)
        return result
    except Exception as exc:
        result = {
            "status": "failed",
            **exam_metadata(moving),
            "fixed_reference_study_id": fixed_reference.study_id,
            "error": str(exc),
        }
        write_json(paths["metadata"], result)
        return result
    finally:
        if not keep_temp:
            shutil.rmtree(case_tmp, ignore_errors=True)


def process_patient(
    patient: str,
    items: Sequence[Exam],
    output_dir: Path,
    temp_dir: Path,
    overwrite: bool,
    transform_type: str,
    threads: int,
    random_seed: Optional[int],
    keep_temp: bool,
    verbose_ants: bool,
) -> List[Dict[str, object]]:
    configure_runtime(temp_dir, threads)
    items = sorted(items, key=lambda item: item.time_index)
    reference = items[0]
    LOGGER.info("Patient %s reference=t%s timepoints=%s", patient, reference.time_index, len(items))
    results: List[Dict[str, object]] = []
    for exam in items:
        if exam.time_index == reference.time_index:
            result = process_reference(exam, output_dir, overwrite)
        else:
            result = register_exam(
                fixed_reference=reference,
                moving=exam,
                output_dir=output_dir,
                temp_dir=temp_dir,
                overwrite=overwrite,
                transform_type=transform_type,
                threads=threads,
                random_seed=random_seed,
                keep_temp=keep_temp,
                verbose_ants=verbose_ants,
            )
        results.append(result)
    return results


def write_manifest_csv(path: Path, results: Sequence[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient",
        "time_index",
        "study_id",
        "status",
        "transform_type",
        "transform_path",
        "t1ce_output",
        "t1_output",
        "label_status",
        "label_output",
        "error",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            outputs = result.get("outputs", {}) or {}
            label = outputs.get("label", {}) if isinstance(outputs.get("label"), dict) else {}
            t1_value = outputs.get("t1")
            t1_output = t1_value.get("output_path") if isinstance(t1_value, dict) else t1_value
            writer.writerow(
                {
                    "patient": result.get("patient"),
                    "time_index": result.get("time_index"),
                    "study_id": result.get("study_id"),
                    "status": result.get("status"),
                    "transform_type": result.get("transform_type"),
                    "transform_path": result.get("transform_path"),
                    "t1ce_output": outputs.get("t1ce"),
                    "t1_output": t1_output,
                    "label_status": label.get("status"),
                    "label_output": label.get("output_path"),
                    "error": result.get("error"),
                }
            )


def write_reports(output_dir: Path, args: argparse.Namespace, results: Sequence[Dict[str, object]]) -> None:
    status_counts: Dict[str, int] = {}
    for result in results:
        status = str(result.get("status"))
        status_counts[status] = status_counts.get(status, 0) + 1
    write_json(
        output_dir / "summary.json",
        {
            "timestamp": datetime.now().isoformat(),
            "manifest": str(args.manifest),
            "output_dir": str(output_dir),
            "result_timepoints": len(results),
            "status_counts": status_counts,
            "transform_type": args.transform_type,
            "random_seed": args.random_seed,
            "threads": args.threads,
            "workers": args.workers,
        },
    )
    write_manifest_csv(output_dir / "manifest.csv", results)
    write_json(output_dir / "failed_timepoints.json", [item for item in results if item.get("status") == "failed"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True, help="Exam manifest CSV (see bm_longitudinal/manifest.py)")
    parser.add_argument("--output-dir", required=True, help="Registered output directory")
    parser.add_argument("--temp-dir", default=None, help="Temporary workspace (default: <output-dir>/_tmp)")
    parser.add_argument("--patient-id", nargs="+", default=None, help="Optional patient filter")
    parser.add_argument("--transform-type", default="AffineFast", help="ANTsPy transform type (default AffineFast)")
    parser.add_argument("--threads", type=int, default=4, help="ITK/ANTs threads per worker")
    parser.add_argument("--workers", type=int, default=16, help="Patients processed concurrently; 1 = serial")
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED, help="ANTs random seed")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing registered outputs")
    parser.add_argument("--keep-temp", action="store_true", help="Keep per-exam temporary registration folders")
    parser.add_argument("--verbose", action="store_true", help="Enable Python debug logging")
    parser.add_argument("--verbose-ants", action="store_true", help="Enable ANTs registration verbose output")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.verbose)
    output_dir = Path(args.output_dir)
    temp_dir = Path(args.temp_dir) if args.temp_dir else output_dir / "_tmp"
    output_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)
    args.threads = max(1, int(args.threads))
    args.workers = max(1, int(args.workers))
    configure_runtime(temp_dir, args.threads)

    exams = filter_patients(read_manifest(Path(args.manifest)), args.patient_id)
    grouped = group_by_patient(exams)
    common = dict(
        output_dir=output_dir,
        temp_dir=temp_dir,
        overwrite=args.overwrite,
        transform_type=args.transform_type,
        threads=args.threads,
        random_seed=args.random_seed,
        keep_temp=args.keep_temp,
        verbose_ants=args.verbose_ants,
    )

    results: List[Dict[str, object]] = []
    if args.workers == 1:
        for patient, items in tqdm(grouped.items(), total=len(grouped), desc="Registering patients", unit="patient"):
            results.extend(process_patient(patient=patient, items=items, **common))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(process_patient, patient, items, **common): patient
                for patient, items in grouped.items()
            }
            for future in tqdm(as_completed(futures), total=len(futures), desc="Registering patients", unit="patient"):
                patient = futures[future]
                try:
                    results.extend(future.result())
                except Exception as exc:
                    LOGGER.error("Patient %s failed before per-exam reporting: %s", patient, exc)
                    results.append({"status": "failed", "patient": patient, "time_index": None, "error": str(exc)})

    results = sorted(results, key=lambda item: (str(item.get("patient")), int(item.get("time_index") or -1)))
    write_reports(output_dir, args, results)
    if not args.keep_temp:
        shutil.rmtree(temp_dir / "matplotlib", ignore_errors=True)
    failed_count = sum(1 for item in results if item.get("status") == "failed")
    print(f"Done. patients={len(grouped)} timepoints={len(results)} failed={failed_count} output_dir={output_dir}")


if __name__ == "__main__":
    main()
