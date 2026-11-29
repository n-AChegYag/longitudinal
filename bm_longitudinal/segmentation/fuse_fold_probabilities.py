#!/usr/bin/env python3
"""Fuse per-fold nnU-Net outputs by probability averaging.

Each fold of the 5-fold segmentation model is first run with nnU-Net v2 and
``--save_probabilities``, for example::

    nnUNetv2_predict_from_modelfolder -m <model_folder> -f <fold> -chk <checkpoint> \
        -i <input_dir> -o <fold_dir> --save_probabilities

so that each ``<fold_dir>`` contains ``<case>.npz`` (class probabilities) and
``<case>.nii.gz`` (fold prediction, used only as the geometry reference).

This script averages the foreground probability over folds and thresholds the
mean at 0.5 (strictly greater than). Outputs per case::

    <output-root>/<case>/<case>_brain_metastasis_prediction.nii.gz   # uint8 mask
    <output-root>/<case>/<case>_mean_probability.nii.gz              # float32
    <output-root>/<case>/<case>_fusion_info.json

The segmentation model weights and its inference environment are not part of
this repository.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import SimpleITK as sitk

from ..utils import write_json

DEFAULT_THRESHOLD = 0.5


def load_foreground_probability(npz_path: Path) -> np.ndarray:
    with np.load(npz_path) as data:
        if "probabilities" in data:
            probabilities = data["probabilities"]
        else:
            probabilities = data[list(data.keys())[0]]
    if probabilities.ndim == 4:
        if probabilities.shape[0] < 2:
            return probabilities[0].astype(np.float32, copy=False)
        return probabilities[1].astype(np.float32, copy=False)
    if probabilities.ndim == 3:
        return probabilities.astype(np.float32, copy=False)
    raise ValueError(f"Unsupported probability array shape: {probabilities.shape}")


def expected_outputs(output_root: Path, case_id: str) -> Dict[str, Path]:
    case_dir = output_root / case_id
    return {
        "prediction": case_dir / f"{case_id}_brain_metastasis_prediction.nii.gz",
        "mean_probability": case_dir / f"{case_id}_mean_probability.nii.gz",
        "fusion_info": case_dir / f"{case_id}_fusion_info.json",
    }


def fuse_case(
    case_id: str,
    fold_dirs: Sequence[Path],
    output_root: Path,
    threshold: float,
    overwrite: bool,
) -> Dict[str, object]:
    expected = expected_outputs(output_root, case_id)
    if not overwrite and all(path.is_file() for path in expected.values()):
        return {"case_id": case_id, "status": "skipped_existing"}

    ensemble_prob: Optional[np.ndarray] = None
    reference_image: Optional[sitk.Image] = None
    fold_files: List[str] = []
    for fold_dir in fold_dirs:
        prob_file = fold_dir / f"{case_id}.npz"
        pred_file = fold_dir / f"{case_id}.nii.gz"
        if not prob_file.is_file():
            raise FileNotFoundError(f"Missing fold probability file: {prob_file}")
        if not pred_file.is_file():
            raise FileNotFoundError(f"Missing fold prediction file: {pred_file}")
        prob_array = load_foreground_probability(prob_file)
        if ensemble_prob is None:
            ensemble_prob = np.zeros(prob_array.shape, dtype=np.float32)
            reference_image = sitk.ReadImage(str(pred_file))
        elif ensemble_prob.shape != prob_array.shape:
            raise ValueError(f"{case_id}: probability shape mismatch {prob_array.shape} vs {ensemble_prob.shape}")
        ensemble_prob += prob_array
        fold_files.append(prob_file.name)

    if ensemble_prob is None or reference_image is None:
        raise FileNotFoundError(f"{case_id}: no fold probabilities to fuse")

    ensemble_prob /= len(fold_dirs)
    ensemble_pred = (ensemble_prob > threshold).astype(np.uint8)

    expected["prediction"].parent.mkdir(parents=True, exist_ok=True)
    pred_image = sitk.GetImageFromArray(ensemble_pred)
    pred_image.CopyInformation(reference_image)
    sitk.WriteImage(pred_image, str(expected["prediction"]))

    prob_image = sitk.GetImageFromArray(ensemble_prob.astype(np.float32, copy=False))
    prob_image.CopyInformation(reference_image)
    sitk.WriteImage(prob_image, str(expected["mean_probability"]))

    write_json(
        expected["fusion_info"],
        {
            "case_id": case_id,
            "method": "prob_mean",
            "num_folds": len(fold_dirs),
            "threshold": threshold,
            "fold_probability_files": fold_files,
        },
    )
    return {"case_id": case_id, "status": "success"}


def discover_cases(fold_dir: Path) -> List[str]:
    return sorted(path.name[: -len(".npz")] for path in fold_dir.glob("*.npz"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fold-dirs", nargs="+", required=True, help="nnU-Net output folders, one per fold")
    parser.add_argument("--output-root", required=True, help="Output directory for fused masks/probabilities")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Mean-probability threshold (default 0.5)")
    parser.add_argument("--case-id", nargs="+", default=None, help="Optional subset of case ids")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fold_dirs = [Path(path) for path in args.fold_dirs]
    output_root = Path(args.output_root)
    case_ids = args.case_id or discover_cases(fold_dirs[0])
    if not case_ids:
        raise FileNotFoundError(f"No *.npz probability files found in {fold_dirs[0]}")
    results = []
    for case_id in case_ids:
        result = fuse_case(case_id, fold_dirs, output_root, args.threshold, args.overwrite)
        results.append(result)
        print(f"{case_id}: {result['status']}", flush=True)
    print(f"Done. cases={len(results)} output_root={output_root}")


if __name__ == "__main__":
    main()
