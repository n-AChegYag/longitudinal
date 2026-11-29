"""Exam manifest used by the preprocessing steps.

The manifest is a CSV file with one row per MRI exam (timepoint)::

    patient_id,time_index,study_id,exam_date,t1,t1ce,label,prediction,probability

Required columns: ``patient_id``, ``time_index``, ``t1``, ``t1ce``.
Optional columns (may be absent or blank):

``study_id``     free-text exam identifier, defaults to ``<patient_id>_<time_index>``
``exam_date``    ISO date (YYYY-MM-DD); only used to express follow-up intervals in months
``label``        reference lesion mask (NIfTI) in the exam's native space
``prediction``   binary segmentation mask (NIfTI) in the segmentation model's native space
``probability``  mean foreground probability map (NIfTI) in the same space as ``prediction``

Relative paths are resolved against the directory that contains the manifest.
For each patient the exam with the smallest ``time_index`` is the baseline.

Use pseudonymised patient identifiers. ``patient_id`` is written into output
file names and tables.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

REQUIRED_COLUMNS = ("patient_id", "time_index", "t1", "t1ce")
OPTIONAL_PATH_COLUMNS = ("label", "prediction", "probability")


@dataclass(frozen=True)
class Exam:
    patient: str
    time_index: int
    study_id: str
    date: Optional[str]
    t1_path: Path
    t1ce_path: Path
    label_path: Optional[Path] = None
    prediction_path: Optional[Path] = None
    probability_path: Optional[Path] = None

    @property
    def stem(self) -> str:
        return f"{self.patient}_{self.time_index}"

    @property
    def output_stem(self) -> str:
        return f"{self.patient}_{self.time_index}_to_time0"


def _clean(value: Optional[str]) -> str:
    return (value or "").strip()


def resolve_path(raw: Optional[str], base_dir: Path) -> Optional[Path]:
    value = _clean(raw)
    if not value:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path


def read_rows(manifest_path: Path, required: Sequence[str] = REQUIRED_COLUMNS) -> List[Dict[str, str]]:
    manifest_path = Path(manifest_path)
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        missing = sorted(set(required) - columns)
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing required columns: {missing}")
        rows = [dict(row) for row in reader]
    if not rows:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    seen = set()
    for row in rows:
        key = (_clean(row["patient_id"]), int(_clean(row["time_index"])))
        if key in seen:
            raise ValueError(f"Duplicate (patient_id, time_index) in manifest: {key}")
        seen.add(key)
    return rows


def read_manifest(manifest_path: Path, check_files: bool = True) -> List[Exam]:
    manifest_path = Path(manifest_path)
    base_dir = manifest_path.resolve().parent
    exams: List[Exam] = []
    for row in read_rows(manifest_path):
        patient = _clean(row["patient_id"])
        time_index = int(_clean(row["time_index"]))
        exam = Exam(
            patient=patient,
            time_index=time_index,
            study_id=_clean(row.get("study_id")) or f"{patient}_{time_index}",
            date=_clean(row.get("exam_date")) or None,
            t1_path=resolve_path(row["t1"], base_dir),
            t1ce_path=resolve_path(row["t1ce"], base_dir),
            label_path=resolve_path(row.get("label"), base_dir),
            prediction_path=resolve_path(row.get("prediction"), base_dir),
            probability_path=resolve_path(row.get("probability"), base_dir),
        )
        if check_files:
            for name in ("t1_path", "t1ce_path", "label_path", "prediction_path", "probability_path"):
                path = getattr(exam, name)
                if path is not None and not path.is_file():
                    raise FileNotFoundError(f"{name} listed in manifest does not exist: {path}")
        exams.append(exam)
    return sorted(exams, key=lambda item: (item.patient, item.time_index))


def group_by_patient(exams: Sequence[Exam]) -> Dict[str, List[Exam]]:
    grouped: Dict[str, List[Exam]] = {}
    for exam in exams:
        grouped.setdefault(exam.patient, []).append(exam)
    return {patient: sorted(items, key=lambda item: item.time_index) for patient, items in sorted(grouped.items())}


def filter_patients(exams: Sequence[Exam], patient_ids: Optional[Iterable[str]]) -> List[Exam]:
    selected = set(patient_ids or [])
    if not selected:
        return list(exams)
    found = {exam.patient for exam in exams if exam.patient in selected}
    missing = sorted(selected - found)
    if missing:
        raise ValueError(f"Requested patients not found in manifest: {missing}")
    return [exam for exam in exams if exam.patient in selected]
