#!/usr/bin/env bash
# End-to-end example with the parameters used in the paper.
# Run from the repository root. Replace the paths below with your own.
set -euo pipefail

PY=${PY:-python}            # analysis environment (requirements.txt)
PY_ANTS=${PY_ANTS:-python}  # registration environment (requirements-registration.txt)

WORK=${WORK:-./work}
RT_MANIFEST=${RT_MANIFEST:-examples/rtstruct_manifest_example.csv}
MANIFEST=${MANIFEST:-examples/manifest_example.csv}
FOLD_DIRS=${FOLD_DIRS:-"$WORK/nnunet/fold_0 $WORK/nnunet/fold_1 $WORK/nnunet/fold_2 $WORK/nnunet/fold_3 $WORK/nnunet/fold_4"}

# 1. Reference masks from RTSTRUCT (T1CE first, T1 fallback).
#    Point the `label` column of $MANIFEST at the masks written here.
$PY -m bm_longitudinal.preprocessing.rtstruct_to_label \
    --manifest "$RT_MANIFEST" --output-dir "$WORK/labels"

# 2. Probability averaging over the five segmentation folds (threshold 0.5).
#    Point the `prediction`/`probability` columns of $MANIFEST at these files.
# shellcheck disable=SC2086
$PY -m bm_longitudinal.segmentation.fuse_fold_probabilities \
    --fold-dirs $FOLD_DIRS --output-root "$WORK/segmentation"

# 3. Affine registration of follow-up T1CE to baseline T1CE (AffineFast, seed 260609);
#    T1 linear, reference mask nearest-neighbour.
$PY_ANTS -m bm_longitudinal.preprocessing.register_to_baseline \
    --manifest "$MANIFEST" --output-dir "$WORK/registered" --workers 16 --threads 4

# 4. Same transforms applied to the segmentation outputs
#    (mask nearest-neighbour, probability linear).
$PY_ANTS -m bm_longitudinal.preprocessing.warp_predictions_to_baseline \
    --manifest "$MANIFEST" --registered-dir "$WORK/registered" --workers 8 --threads 2

# 5. Candidate false-positive filter (features -> patient-grouped OOF random forest -> filtered masks).
$PY -m bm_longitudinal.fp_filter.run_pipeline \
    --registered-dir "$WORK/registered" \
    --output-dir "$WORK/fp_filter" \
    --filtered-dir "$WORK/registered_fpfiltered"

# 6. Lesion extraction, longitudinal matching, lesion- and patient-level response.
$PY -m bm_longitudinal.longitudinal.run_pipeline \
    --mask-dir "$WORK/registered_fpfiltered" --mask-glob "*_prediction_fpfiltered.nii.gz" \
    --metadata-dir "$WORK/registered" --output-dir "$WORK/longitudinal/prediction_fpfiltered" --prefix prediction

# 6b. The reference masks, processed the same way.
$PY -m bm_longitudinal.longitudinal.run_pipeline \
    --mask-dir "$WORK/registered" --mask-glob "*_label.nii.gz" \
    --metadata-dir "$WORK/registered" --output-dir "$WORK/longitudinal/reference" --prefix reference
