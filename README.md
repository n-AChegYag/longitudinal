# Longitudinal brain-metastasis MRI analysis: method code

This repository holds the processing pipeline used in our study of automated
longitudinal assessment of brain metastases on contrast-enhanced MRI. It starts
from per-exam T1/T1CE images, clinical RTSTRUCT contours and segmentation-model
outputs. It produces:

- false-positive-filtered lesion masks in each patient's baseline space;
- a baseline-to-follow-up lesion graph;
- lesion-level and patient-level response measures.

The repository contains **code only**. It includes no images, masks,
derived tables, trained filter models or segmentation weights.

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

Two Python environments were used:

| Environment | Steps | Requirements |
|---|---|---|
| analysis (Python 3.10) | everything except registration | `requirements.txt` |
| registration (Python 3.8) | `register_to_baseline`, `warp_predictions_to_baseline` | `requirements-registration.txt` |

```bash
pip install -r requirements.txt
```

The pinned versions are the ones used for the paper. scikit-learn 1.7.0 is
required to reproduce the random-forest filter exactly. Run all commands from
the repository root (`python -m bm_longitudinal.<stage>.<step> --help`).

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
| Reference mask | union of all RTSTRUCT ROIs; T1CE contour preferred, T1 fallback; every referenced SOPInstanceUID must be in the MR series |
| Segmentation fusion | mean of 5 fold foreground probabilities; mask = mean > 0.5 (native model space) |
| Registration | ANTsPy `AffineFast`, follow-up T1CE → baseline T1CE, random seed 260609; T1 linear, masks nearest neighbour |
| Prediction warping | same affine; binary mask nearest neighbour, probability linear; baseline exam resampled onto the baseline T1CE grid |
| Components | 26-connectivity, threshold 0.5 |
| Candidate features | size/shape, location, probability statistics, T1CE/T1/(T1CE−T1) contrast vs. 3 mm shell, direction-aware longitudinal features; pseudo-label = overlap with same-exam reference mask |
| Filter model | random forest (500 trees, `max_features="sqrt"`, `min_samples_leaf=2`, `class_weight="balanced_subsample"`, `random_state=260622`); median imputation; univariate F-test top-50 then VIF ≤ 10, fitted inside training folds |
| Cross-validation | 5 outer `GroupKFold` folds by patient; within each training fold, 4 inner folds pick the threshold that removes the most pseudo-false-positive candidates while keeping ≥ 99 % of pseudo-true ones |
| Decision | remove if `p_true_oof` < fold threshold; keep otherwise (`t_high` = 0.80 only labels high-confidence candidates); no diameter cap |
| Lesion matching | overlap ≥ 1 voxel; otherwise distance fallback (volume ratio ≥ 0.05 and centroid ≤ 15 mm, surface ≤ 5 mm, or centroid within baseline box + 10 mm), Hungarian one-to-one assignment |
| Lesion response | merged follow-up volume shared in proportion to baseline volume; enlarged > +20 %, decreased ≤ −30 %; small lesion < 10 mm (also < 5 mm flag) |
| Patient response | intracranial burden = baseline-lesion TETV at follow-up + new-lesion volume; increased ≥ +20 %, decreased ≤ −30 %, otherwise stable |

Candidate features are computed within each patient. Excluding whole patients
therefore leaves the features of the remaining patients unchanged.

## Reproducibility

We re-ran this code on the study data and compared the results with the
outputs reported in the paper. The following were identical:

- candidate features and out-of-fold probabilities;
- selected features and filtered masks;
- lesion tables and the matching graph;
- lesion- and patient-level response tables;
- warped segmentation outputs, probability fusion, and RTSTRUCT conversion.

Re-running ANTs `AffineFast` registration does not reproduce the transforms
bit for bit: multi-threaded random sampling makes them differ slightly between
runs. The reported results use the transforms saved from the original
registration run.

## Not included

- Training, weights and inference environment of the 5-fold segmentation
  model, and the image preprocessing that produced its inputs.
  `segmentation/fuse_fold_probabilities.py` begins from the per-fold
  probability files.
- Site-specific steps: export from the institutional archive, DICOM-to-NIfTI
  conversion, and pairing of RTSTRUCTs with MR series. The pairing is supplied
  through the RTSTRUCT CSV.
- Statistical analysis and reporting: detection evaluation, bootstrap
  confidence intervals, agreement statistics, cohort characteristics, figures
  and tables.

## Privacy

- Use pseudonymised `patient_id` and `study_id` values. They appear in output
  file names and tables.
- Outputs contain exam dates (when `exam_date` is given) and file paths. Treat
  every output folder as patient data and do not commit it; `.gitignore`
  excludes imaging files, tables and models.
- The RTSTRUCT step does not copy ROI names into its outputs.

## Citation

If you use this code, please cite the accompanying article (reference to be
added on publication).
