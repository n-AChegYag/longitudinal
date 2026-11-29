# Longitudinal brain-metastasis MRI analysis: method code

This repository holds the processing pipeline used in our study of automated
longitudinal assessment of brain metastases on contrast-enhanced MRI. It starts
from per-exam T1/T1CE images, clinical RTSTRUCT contours and segmentation-model
outputs. It produces:

- false-positive-filtered lesion masks in each patient's baseline space;
- a baseline-to-follow-up lesion graph;
- lesion-level and patient-level response measures.

The repository contains **code only**.

## Pipeline

```
RTSTRUCT ──► reference mask (per exam)                     preprocessing/rtstruct_to_label.py
5 fold probability maps ──► mean probability, mask > 0.5   segmentation/fuse_fold_probabilities.py
follow-up T1CE ──► affine to baseline T1CE (ANTs)          preprocessing/register_to_baseline.py
masks / probabilities ──► baseline space (same transform)  preprocessing/warp_predictions_to_baseline.py
predicted components ──► candidate features + pseudo-label fp_filter/extract_candidates.py
patient-grouped out-of-fold random forest                  fp_filter/train_filter.py
remove likely false positives ──► filtered masks           fp_filter/apply_filter.py
lesions (26-connected components) ──► metrics              longitudinal/extract_lesion_metrics.py
baseline ↔ follow-up lesion graph                          longitudinal/match_lesions.py
lesion-level response, new lesions                         longitudinal/lesion_response.py
patient-level response (TETV, intracranial burden)         longitudinal/patient_response.py
```

`fp_filter/run_pipeline.py` and `longitudinal/run_pipeline.py` chain the
steps of each stage. `scripts/run_pipeline_example.sh` runs everything with the
paper settings.

## Installation

```bash
pip install -r requirements.txt
```

## Input data

The preprocessing steps read an **exam manifest** (CSV, one row per exam). See
`examples/manifest_example.csv` and the docstring of `bm_longitudinal/manifest.py`.

| column | required | meaning |
|---|---|---|
| `patient_id` | yes | pseudonymised patient identifier |
| `time_index` | yes | exam order; the smallest value is the baseline |
| `t1`, `t1ce` | yes | NIfTI images of the exam |
| `label` | no | reference mask (output of step 1) |
| `prediction`, `probability` | no | segmentation mask and mean probability map (output of step 2) |
| `study_id`, `exam_date` | no | free-text exam id; ISO date, used only to express intervals in months |

The RTSTRUCT step uses its own CSV (`examples/rtstruct_manifest_example.csv`),
which gives the DICOM series and the RTSTRUCT for T1CE and, as a fallback, T1.

After registration every step works on this layout
(`<stem>` = `<patient>_<time_index>_to_time0`):

```
registered/<patient>/<stem>_t1ce.nii.gz
registered/<patient>/<stem>_t1.nii.gz
registered/<patient>/<stem>_label.nii.gz
registered/<patient>/<stem>_prediction.nii.gz
registered/<patient>/<stem>_mean_probability.nii.gz
registered/<patient>/<stem>.json                    # study_id, date, transform
registered/<patient>/transforms/<stem>_affine.mat   # follow-up exams
```

## Settings used in the paper

| Step | Setting |
|---|---|
| Registration | ANTsPy `AffineFast`, follow-up T1CE → baseline T1CE; T1 linear, masks nearest neighbour |
| Prediction warping | same affine; binary mask nearest neighbour, probability linear; baseline exam resampled onto the baseline T1CE grid |
| Components | 26-connectivity, threshold 0.5 |
| Candidate features | size/shape, location, probability statistics, T1CE/T1/(T1CE−T1) contrast vs. 3 mm shell, direction-aware longitudinal features; pseudo-label = overlap with same-exam reference mask |
| Filter model | random forest (500 trees, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`); median imputation; univariate F-test top-50 then VIF ≤ 10, fitted inside training folds |
| Lesion response | merged follow-up volume shared in proportion to baseline volume; enlarged > +20 %, decreased ≤ −30 %; small lesion < 10 mm (also < 5 mm flag) |
| Patient response | intracranial burden = baseline-lesion TETV at follow-up + new-lesion volume; increased ≥ +20 %, decreased ≤ −30 %, otherwise stable |

## Citation

If you use this code, please cite the accompanying article (reference to be
added on publication).
