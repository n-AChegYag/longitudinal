#!/usr/bin/env python3
"""Train the candidate false-positive filter with patient-grouped cross-validation.

* Outer loop: ``GroupKFold`` (5 folds, grouped by patient). Every candidate
  gets an out-of-fold probability ``p_true_oof``.
* Inner loop: within each outer training fold, ``GroupKFold`` (4 folds)
  produces inner out-of-fold scores. The fold threshold ``t_low_fold`` is
  the threshold that removes the most pseudo-false-positive training
  candidates while keeping >= 99% of the pseudo-true ones.
* Feature screening (univariate F-test top-k, then iterative VIF pruning) is
  fitted inside each training fold, so the validation patients are never seen.

Defaults reproduce the configuration used in the paper: random forest,
``--feature-selection univariate_vif --univariate-top-k 50 --vif-threshold 10``,
``--min-true-retention 0.99`` and ``--random-state 260622``.

Outputs: ``candidate_oof_predictions.csv``, ``cv_metrics.csv``,
``thresholds.json``, ``feature_columns.json``,
``selected_feature_columns_after_screening.json``, ``model.joblib`` (final
model refitted on all candidates; not needed for the out-of-fold masks), and
``train_filter_summary.json``.
"""

from __future__ import annotations

import argparse
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .common import (
    choose_threshold_for_retention,
    classification_metrics,
    numeric_feature_columns,
    write_json,
)


IDENTIFIER_OR_LEAKAGE_COLUMNS = {
    "candidate_id",
    "patient",
    "study_id",
    "component_label",
    "time_index",
    "prediction_path",
    "probability_path",
    "label_path",
    "t1ce_path",
    "t1_path",
    "probability_status",
    "t1ce_status",
    "t1_status",
    "target",
    "pseudo_target",
    "manual_label",
    "is_false_positive",
    "label_overlap_voxels",
    "overlapping_label_count",
    "overlapping_label_components",
}


class ConstantProbabilityClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, probability: float = 0.5):
        self.probability = float(probability)

    def fit(self, X, y):  # noqa: D401
        self.classes_ = np.asarray([0, 1], dtype=int)
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.probability, dtype=np.float64)
        return np.vstack([1.0 - p, p]).T


class UnivariateFeatureSelector(BaseEstimator, TransformerMixin):
    """Select numeric features by univariate class association inside CV folds."""

    def __init__(
        self,
        top_k: Optional[int] = None,
        pvalue_threshold: Optional[float] = None,
        min_features_to_select: int = 1,
    ):
        self.top_k = top_k
        self.pvalue_threshold = pvalue_threshold
        self.min_features_to_select = min_features_to_select

    def fit(self, X, y=None):  # noqa: D401
        X_array = np.asarray(X, dtype=np.float64)
        n_features = int(X_array.shape[1])
        self.scores_ = np.full(n_features, np.nan, dtype=np.float64)
        self.pvalues_ = np.full(n_features, np.nan, dtype=np.float64)
        if n_features == 0:
            self.support_ = np.zeros(0, dtype=bool)
            return self
        support = np.ones(n_features, dtype=bool)
        if y is not None and len(np.unique(y)) >= 2:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                warnings.simplefilter("ignore", UserWarning)
                scores, pvalues = f_classif(X_array, y)
            scores = np.nan_to_num(scores, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
            pvalues = np.nan_to_num(pvalues, nan=1.0, posinf=1.0, neginf=1.0)
            self.scores_ = scores
            self.pvalues_ = pvalues
            support = np.ones(n_features, dtype=bool)
            if self.pvalue_threshold is not None:
                support &= pvalues <= float(self.pvalue_threshold)
            if self.top_k is not None and int(self.top_k) > 0:
                candidate_idx = np.where(support)[0]
                if candidate_idx.size > int(self.top_k):
                    order = np.argsort(scores[candidate_idx])[::-1]
                    keep_idx = candidate_idx[order[: int(self.top_k)]]
                    support = np.zeros(n_features, dtype=bool)
                    support[keep_idx] = True
        min_features = max(1, min(int(self.min_features_to_select), n_features))
        if int(support.sum()) < min_features:
            order = np.argsort(np.nan_to_num(self.scores_, nan=-np.inf))[::-1]
            support = np.zeros(n_features, dtype=bool)
            support[order[:min_features]] = True
        self.support_ = support
        return self

    def transform(self, X):  # noqa: D401
        return np.asarray(X)[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_


class VIFPruner(BaseEstimator, TransformerMixin):
    """Iteratively remove high-multicollinearity features inside CV folds."""

    def __init__(
        self,
        threshold: float = 10.0,
        max_features: Optional[int] = None,
        min_features_to_select: int = 1,
    ):
        self.threshold = threshold
        self.max_features = max_features
        self.min_features_to_select = min_features_to_select

    def fit(self, X, y=None):  # noqa: D401, ARG002
        X_array = np.asarray(X, dtype=np.float64)
        n_features = int(X_array.shape[1])
        selected = list(range(n_features))
        min_features = max(1, min(int(self.min_features_to_select), n_features)) if n_features else 0
        removed: List[Dict[str, float]] = []
        while len(selected) > min_features:
            X_selected = X_array[:, selected]
            std = np.std(X_selected, axis=0)
            constant_positions = np.where(std <= 1e-12)[0]
            if constant_positions.size:
                drop_pos = int(constant_positions[0])
                drop_vif = np.inf
            else:
                centered = X_selected - np.mean(X_selected, axis=0, keepdims=True)
                scaled = centered / std[None, :]
                corr = np.corrcoef(scaled, rowvar=False)
                if np.ndim(corr) == 0:
                    break
                corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
                np.fill_diagonal(corr, 1.0)
                try:
                    vifs = np.diag(np.linalg.pinv(corr))
                except np.linalg.LinAlgError:
                    break
                drop_pos = int(np.nanargmax(vifs))
                drop_vif = float(vifs[drop_pos])
                over_vif = drop_vif > float(self.threshold)
                over_count = self.max_features is not None and len(selected) > int(self.max_features)
                if not over_vif and not over_count:
                    break
            removed.append({"feature_index": int(selected[drop_pos]), "vif": float(drop_vif)})
            del selected[drop_pos]
        support = np.zeros(n_features, dtype=bool)
        support[selected] = True
        self.support_ = support
        self.selected_indices_ = np.asarray(selected, dtype=int)
        self.removed_features_ = removed
        return self

    def transform(self, X):  # noqa: D401
        return np.asarray(X)[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_


def feature_selection_steps(args: argparse.Namespace) -> List[Tuple[str, object]]:
    mode = args.feature_selection
    steps: List[Tuple[str, object]] = []
    min_features = int(args.feature_selection_min_features)
    if mode in {"univariate", "univariate_vif"}:
        steps.append(
            (
                "univariate",
                UnivariateFeatureSelector(
                    top_k=args.univariate_top_k,
                    pvalue_threshold=args.univariate_pvalue_threshold,
                    min_features_to_select=min_features,
                ),
            )
        )
    if mode in {"vif", "univariate_vif"}:
        steps.append(
            (
                "vif",
                VIFPruner(
                    threshold=args.vif_threshold,
                    min_features_to_select=min_features,
                ),
            )
        )
    return steps


def selected_feature_names(estimator, feature_columns: Sequence[str]) -> List[str]:
    names = list(feature_columns)
    if not hasattr(estimator, "steps"):
        return names
    for _step_name, step in estimator.steps:
        if hasattr(step, "get_support"):
            support = np.asarray(step.get_support(), dtype=bool)
            names = [name for name, keep in zip(names, support) if keep]
    return names


def build_estimator(model_name: str, random_state: int, args: argparse.Namespace):
    model_name = model_name.lower()
    selectors = feature_selection_steps(args)
    if model_name == "logistic":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                *selectors,
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "hgb":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                *selectors,
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        l2_regularization=0.01,
                        max_leaf_nodes=15,
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if model_name == "rf":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                *selectors,
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=500,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
    raise ValueError("--model must be one of: hgb, logistic, rf")


def predict_scores(estimator, X: pd.DataFrame) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1].astype(np.float64)
    raw = estimator.decision_function(X)
    return (1.0 / (1.0 + np.exp(-raw))).astype(np.float64)


def selected_features(df: pd.DataFrame) -> List[str]:
    excluded = set(IDENTIFIER_OR_LEAKAGE_COLUMNS)
    excluded.update(col for col in df.columns if col.endswith("_path") or col.endswith("_status"))
    excluded.update(col for col in df.columns if col.startswith("overlapping_label"))
    return numeric_feature_columns(df, excluded)


def prepare_training_table(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(args.candidate_table, dtype={"patient": str})
    if df.empty:
        raise ValueError(f"Candidate table is empty: {args.candidate_table}")
    df["patient"] = df["patient"].astype(str)
    if args.label_source == "manual":
        if "manual_label" not in df.columns:
            raise ValueError("--label-source manual requires a manual_label column")
        df = df[df["manual_label"].isin([0, 1])].copy()
        df["target"] = df["manual_label"].astype(int)
    else:
        if "pseudo_target" in df.columns:
            df["target"] = df["pseudo_target"].astype(int)
        elif "target" in df.columns:
            df["target"] = df["target"].astype(int)
        else:
            raise ValueError("Candidate table must contain target or pseudo_target")
    if args.limit_patients is not None:
        patients = sorted(df["patient"].unique())[: max(0, int(args.limit_patients))]
        df = df[df["patient"].isin(patients)].copy()
    if df.empty:
        raise ValueError("No candidates remain after filtering.")
    if len(np.unique(df["target"].astype(int))) < 2:
        raise ValueError("Training requires both true and false-positive candidates.")
    return df.reset_index(drop=True)


def adjusted_split_count(y: np.ndarray, groups: np.ndarray, requested: int) -> int:
    unique_groups = len(np.unique(groups))
    return max(2, min(int(requested), unique_groups))


def fit_model(estimator, X: pd.DataFrame, y: np.ndarray):
    unique = np.unique(y)
    if len(unique) == 1:
        return ConstantProbabilityClassifier(float(unique[0])).fit(X, y)
    model = clone(estimator)
    model.fit(X, y)
    return model


def group_oof_scores(
    estimator,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    folds: int,
) -> np.ndarray:
    if len(np.unique(groups)) < 2 or len(np.unique(y)) < 2:
        model = fit_model(estimator, X, y)
        return predict_scores(model, X)
    n_splits = adjusted_split_count(y, groups, folds)
    scores = np.full(len(X), np.nan, dtype=np.float64)
    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, valid_idx in splitter.split(X, y, groups):
        model = fit_model(estimator, X.iloc[train_idx], y[train_idx])
        scores[valid_idx] = predict_scores(model, X.iloc[valid_idx])
    if np.isnan(scores).any():
        model = fit_model(estimator, X, y)
        scores[np.isnan(scores)] = predict_scores(model, X.iloc[np.where(np.isnan(scores))[0]])
    return scores


def preliminary_label(
    score: float,
    threshold: float,
    diameter_mm: float,
    t_high: float,
    max_auto_remove_diameter_mm: float | None,
) -> str:
    if score >= t_high:
        return "high_confidence_true"
    if score < threshold:
        if max_auto_remove_diameter_mm is None:
            return "likely_fp"
        if diameter_mm < max_auto_remove_diameter_mm:
            return "likely_fp"
        return "review_safety_large_candidate"
    return "review"


def run_oof_training(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object], object]:
    X = df[list(feature_cols)].copy()
    y = df["target"].astype(int).to_numpy()
    groups = df["patient"].astype(str).to_numpy()
    n_splits = adjusted_split_count(y, groups, args.cv_folds)
    splitter = GroupKFold(n_splits=n_splits)
    estimator = build_estimator(args.model, args.random_state, args)

    oof_scores = np.full(len(df), np.nan, dtype=np.float64)
    oof_thresholds = np.full(len(df), np.nan, dtype=np.float64)
    oof_fold = np.full(len(df), -1, dtype=np.int64)
    cv_rows: List[Dict[str, object]] = []
    threshold_rows: List[Dict[str, object]] = []

    for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups), start=1):
        train_patients = set(groups[train_idx])
        valid_patients = set(groups[valid_idx])
        leakage = sorted(train_patients & valid_patients)
        if leakage:
            raise RuntimeError(f"Patient leakage detected in fold {fold}: {leakage[:5]}")
        X_train = X.iloc[train_idx]
        y_train = y[train_idx]
        groups_train = groups[train_idx]
        inner_scores = group_oof_scores(estimator, X_train, y_train, groups_train, args.inner_folds)
        threshold, threshold_stats = choose_threshold_for_retention(
            y_train,
            inner_scores,
            min_true_retention=args.min_true_retention,
        )
        model = fit_model(estimator, X_train, y_train)
        valid_scores = predict_scores(model, X.iloc[valid_idx])
        keep = valid_scores >= threshold
        metrics = classification_metrics(y[valid_idx], valid_scores, keep)
        oof_scores[valid_idx] = valid_scores
        oof_thresholds[valid_idx] = threshold
        oof_fold[valid_idx] = fold
        cv_rows.append(
            {
                "fold": fold,
                "threshold": float(threshold),
                "train_candidates": int(len(train_idx)),
                "valid_candidates": int(len(valid_idx)),
                "train_patients": int(len(train_patients)),
                "valid_patients": int(len(valid_patients)),
                **metrics,
            }
        )
        threshold_rows.append({"fold": fold, "threshold": float(threshold), **threshold_stats})
        fold_selected_feature_cols = selected_feature_names(model, feature_cols)
        cv_rows[-1]["selected_feature_count"] = int(len(fold_selected_feature_cols))
        print(
            f"fold={fold} threshold={threshold:.4f} "
            f"valid_sensitivity={metrics['sensitivity']:.4f} valid_precision={metrics['precision']:.4f} "
            f"fp_removed={metrics['fp_removed']}",
            flush=True,
        )

    if np.isnan(oof_scores).any():
        raise RuntimeError(f"Missing OOF scores for {int(np.isnan(oof_scores).sum())} candidates")

    keep_oof = oof_scores >= oof_thresholds
    oof_metrics = classification_metrics(y, oof_scores, keep_oof)
    global_threshold, global_stats = choose_threshold_for_retention(
        y,
        oof_scores,
        min_true_retention=args.min_true_retention,
    )

    oof_df = df.copy()
    oof_df["fold"] = oof_fold
    oof_df["p_true_oof"] = oof_scores
    oof_df["t_low_fold"] = oof_thresholds
    oof_df["t_low_global_from_oof"] = global_threshold
    oof_df["keep_by_fold_threshold"] = keep_oof.astype(bool)
    oof_df["filter_label_prelim"] = [
        preliminary_label(score, threshold, diameter, args.t_high, args.max_auto_remove_diameter_mm)
        for score, threshold, diameter in zip(oof_scores, oof_thresholds, oof_df["diameter_mm"].astype(float))
    ]

    final_model = fit_model(estimator, X, y)
    final_selected_feature_cols = selected_feature_names(final_model, feature_cols)
    model_bundle = {
        "model": final_model,
        "model_name": args.model,
        "feature_columns": list(feature_cols),
        "selected_feature_columns": final_selected_feature_cols,
        "feature_selection": {
            "mode": args.feature_selection,
            "univariate_top_k": args.univariate_top_k,
            "univariate_pvalue_threshold": args.univariate_pvalue_threshold,
            "vif_threshold": float(args.vif_threshold),
            "min_features_to_select": int(args.feature_selection_min_features),
        },
        "global_threshold_from_oof": float(global_threshold),
        "min_true_retention": float(args.min_true_retention),
        "t_high": float(args.t_high),
        "max_auto_remove_diameter_mm": (
            None if args.max_auto_remove_diameter_mm is None else float(args.max_auto_remove_diameter_mm)
        ),
        "trained_at": datetime.now().isoformat(),
    }
    threshold_payload = {
        "fold_thresholds": threshold_rows,
        "global_threshold_from_oof": float(global_threshold),
        "global_threshold_stats_from_oof": global_stats,
        "oof_metrics": oof_metrics,
        "cv_folds": n_splits,
        "inner_folds": int(args.inner_folds),
        "feature_columns": list(feature_cols),
        "selected_feature_columns": final_selected_feature_cols,
        "feature_selection": model_bundle["feature_selection"],
    }
    return oof_df, pd.DataFrame(cv_rows), threshold_payload, model_bundle


def write_outputs(
    oof_df: pd.DataFrame,
    cv_df: pd.DataFrame,
    threshold_payload: Dict[str, object],
    model_bundle: object,
    feature_cols: Sequence[str],
    args: argparse.Namespace,
) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = args.output_dir / "candidate_oof_predictions.csv"
    cv_path = args.output_dir / "cv_metrics.csv"
    model_path = args.output_dir / "model.joblib"
    threshold_path = args.output_dir / "thresholds.json"
    feature_path = args.output_dir / "feature_columns.json"
    selected_feature_path = args.output_dir / "selected_feature_columns_after_screening.json"
    summary_path = args.output_dir / "train_filter_summary.json"
    oof_df.to_csv(oof_path, index=False)
    cv_df.to_csv(cv_path, index=False)
    joblib.dump(model_bundle, model_path)
    write_json(threshold_path, threshold_payload)
    write_json(feature_path, list(feature_cols))
    selected_feature_cols = (
        model_bundle.get("selected_feature_columns", list(feature_cols))
        if isinstance(model_bundle, dict)
        else list(feature_cols)
    )
    write_json(selected_feature_path, selected_feature_cols)
    write_json(
        summary_path,
        {
            "created_at": datetime.now().isoformat(),
            "candidate_table": str(args.candidate_table),
            "output_dir": str(args.output_dir),
            "model": args.model,
            "label_source": args.label_source,
            "candidate_oof_predictions": str(oof_path),
            "cv_metrics": str(cv_path),
            "model_path": str(model_path),
            "thresholds_json": str(threshold_path),
            "feature_columns_json": str(feature_path),
            "selected_feature_columns_after_screening_json": str(selected_feature_path),
            "feature_count": int(len(feature_cols)),
            "selected_feature_count_after_screening": int(len(selected_feature_cols)),
            "feature_selection": (
                model_bundle.get("feature_selection", {"mode": "none"})
                if isinstance(model_bundle, dict)
                else {"mode": "none"}
            ),
            "candidates": int(len(oof_df)),
            "patients": int(oof_df["patient"].nunique()),
            "oof_metrics": threshold_payload["oof_metrics"],
            "likely_fp_candidates": int((oof_df["filter_label_prelim"] == "likely_fp").sum()),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--candidate-table", required=True, help="candidate_table.csv from extract_candidates")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", choices=("hgb", "logistic", "rf"), default="rf")
    parser.add_argument(
        "--feature-selection",
        choices=("none", "univariate", "vif", "univariate_vif"),
        default="univariate_vif",
        help="In-pipeline feature screening fitted inside each training fold.",
    )
    parser.add_argument(
        "--univariate-top-k",
        type=int,
        default=50,
        help="Keep at most this many features after univariate screening.",
    )
    parser.add_argument(
        "--univariate-pvalue-threshold",
        type=float,
        default=None,
        help="Keep features with f_classif p-value at or below this threshold before optional top-k.",
    )
    parser.add_argument(
        "--vif-threshold",
        type=float,
        default=10.0,
        help="Iteratively drop features with VIF above this threshold when VIF screening is enabled.",
    )
    parser.add_argument(
        "--feature-selection-min-features",
        type=int,
        default=1,
        help="Minimum number of features retained by each screening step.",
    )
    parser.add_argument("--label-source", choices=("pseudo", "manual"), default="pseudo")
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--min-true-retention", type=float, default=0.99)
    parser.add_argument("--t-high", type=float, default=0.80)
    parser.add_argument(
        "--max-auto-remove-diameter-mm",
        type=float,
        default=None,
        help="Optional diameter cap for automatic FP removal; disabled by default.",
    )
    parser.add_argument("--random-state", type=int, default=260622)
    parser.add_argument("--limit-patients", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.candidate_table = Path(args.candidate_table)
    args.output_dir = Path(args.output_dir)
    df = prepare_training_table(args)
    feature_cols = selected_features(df)
    if not feature_cols:
        raise ValueError("No numeric feature columns available for training.")
    print(
        f"Training {args.model}: candidates={len(df)} patients={df['patient'].nunique()} features={len(feature_cols)}",
        flush=True,
    )
    oof_df, cv_df, threshold_payload, model_bundle = run_oof_training(df, feature_cols, args)
    write_outputs(oof_df, cv_df, threshold_payload, model_bundle, feature_cols, args)
    metrics = threshold_payload["oof_metrics"]
    print(
        "Done. "
        f"sensitivity={metrics['sensitivity']:.4f} precision={metrics['precision']:.4f} "
        f"fp_removed={int(metrics['fp_removed'])} output_dir={args.output_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
