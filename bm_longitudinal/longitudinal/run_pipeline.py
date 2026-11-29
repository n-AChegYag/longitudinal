#!/usr/bin/env python3
"""Run the longitudinal analysis end to end.

extract_lesion_metrics -> match_lesions -> lesion_response -> patient_response

Typical use::

    # FP-filtered model masks
    python -m bm_longitudinal.longitudinal.run_pipeline \
        --mask-dir <filtered-dir> --mask-glob "*_prediction_fpfiltered.nii.gz" \
        --metadata-dir <registered-dir> --output-dir <out>/prediction_fpfiltered

    # reference masks, processed the same way
    python -m bm_longitudinal.longitudinal.run_pipeline \
        --mask-dir <registered-dir> --mask-glob "*_label.nii.gz" \
        --metadata-dir <registered-dir> --output-dir <out>/reference
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List

from ..utils import write_json

MODULE_ROOT = "bm_longitudinal.longitudinal"


def run_command(command: List[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mask-dir", required=True, help="Directory searched recursively for baseline-space masks")
    parser.add_argument("--mask-glob", default="*_prediction_fpfiltered.nii.gz", help="Mask file glob")
    parser.add_argument(
        "--metadata-dir",
        required=True,
        help="Registered directory holding <patient>_<t>_to_time0.json (exam dates for interval computation)",
    )
    parser.add_argument("--output-dir", required=True, help="Root output directory")
    parser.add_argument("--prefix", default="prediction", help="Prefix for all output tables")
    parser.add_argument("--workers", type=int, default=8, help="Parallel workers for lesion matching")
    parser.add_argument("--max-exact-diameter-points", type=int, default=5000)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test on the first N masks")
    parser.add_argument("--skip-patient-response", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    analysis_dir = output_dir / "lesions"
    response_dir = output_dir / "lesion_response"
    patient_dir = output_dir / "patient_response"

    metrics_prefix = f"{args.prefix}_lesion_metrics"
    matching_prefix = f"{args.prefix}_lesion_matching"
    response_prefix = f"{args.prefix}_lesion_response"
    patient_prefix = f"{args.prefix}_patient_response"

    lesion_table = analysis_dir / f"{metrics_prefix}.csv"
    timepoint_table = analysis_dir / f"{metrics_prefix}_timepoints.csv"
    edge_table = analysis_dir / f"{matching_prefix}_edges.csv"
    status_table = analysis_dir / f"{matching_prefix}_lesion_status.csv"
    baseline_response = response_dir / f"{response_prefix}_baseline_lesion_response.csv"
    new_lesions = response_dir / f"{response_prefix}_new_lesions.csv"

    python = sys.executable
    extract_cmd = [
        python, "-m", f"{MODULE_ROOT}.extract_lesion_metrics",
        "--registered-dir", str(args.mask_dir),
        "--output-dir", str(analysis_dir),
        "--output-prefix", metrics_prefix,
        "--mask-glob", args.mask_glob,
        "--max-exact-diameter-points", str(args.max_exact_diameter_points),
    ]
    if args.limit is not None:
        extract_cmd.extend(["--limit", str(args.limit)])
    run_command(extract_cmd)

    run_command([
        python, "-m", f"{MODULE_ROOT}.match_lesions",
        "--lesion-table", str(lesion_table),
        "--output-dir", str(analysis_dir),
        "--output-prefix", matching_prefix,
        "--workers", str(args.workers),
    ])

    run_command([
        python, "-m", f"{MODULE_ROOT}.lesion_response",
        "--lesion-table", str(lesion_table),
        "--timepoint-table", str(timepoint_table),
        "--edge-table", str(edge_table),
        "--status-table", str(status_table),
        "--registered-dir", str(args.metadata_dir),
        "--output-dir", str(response_dir),
        "--output-prefix", response_prefix,
    ])

    if not args.skip_patient_response:
        run_command([
            python, "-m", f"{MODULE_ROOT}.patient_response",
            "--baseline-response-table", str(baseline_response),
            "--new-lesions-table", str(new_lesions),
            "--output-dir", str(patient_dir),
            "--output-prefix", patient_prefix,
        ])

    write_json(
        output_dir / "run_pipeline_summary.json",
        {
            "created_at": datetime.now().isoformat(),
            "mask_dir": str(args.mask_dir),
            "mask_glob": args.mask_glob,
            "metadata_dir": str(args.metadata_dir),
            "output_dir": str(output_dir),
            "prefix": args.prefix,
            "workers": args.workers,
            "limit": args.limit,
        },
    )
    print(f"Done. output_dir={output_dir}")


if __name__ == "__main__":
    main()
