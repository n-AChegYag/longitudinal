"""Longitudinal brain-metastasis MRI analysis pipeline.

Sub-packages
------------
preprocessing
    RTSTRUCT-to-mask conversion, affine registration of follow-up exams to the
    baseline T1CE, and warping of segmentation outputs into baseline space.
segmentation
    Fusion of per-fold segmentation probability maps (probability averaging).
fp_filter
    Candidate-level false-positive filter (feature extraction, patient-grouped
    out-of-fold training, mask filtering).
longitudinal
    Lesion extraction, baseline-to-follow-up lesion matching, and lesion- and
    patient-level response quantification.
"""

__version__ = "1.0.0"
