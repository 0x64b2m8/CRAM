import math
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_COST_MATRIX = {
    "correct_approve_utility": 1.0,
    "correct_reject_utility": 0.0,
    "reject_good_cost": 1.0,
    "approve_bad_cost": 5.0,
}

PERCENT_SCALE = 10 ** 2

CONFUSION_COLUMNS = [
    "True Negatives (Correct Approvals)",
    "False Positives (Wrongly Rejected)",
    "False Negatives (Wrongly Approved)",
    "True Positives (Correct Rejections)",
]

COMMON_TEMPORAL_FORMATS = [
    "%b-%y",
    "%b-%Y",
    "%Y-%m-%d",
    "%Y-%m",
    "%m/%d/%Y",
    "%Y/%m/%d",
]


def resolve_cost_matrix(config=None):
    matrix = dict(DEFAULT_COST_MATRIX)
    if config:
        eval_cfg = config.get("evaluation", {})
        matrix.update(eval_cfg.get("cost_matrix", {}))
    return matrix


def compute_cost_sensitive_metrics_from_confusion(tn, fp, fn, tp, cost_matrix=None):
    matrix = dict(DEFAULT_COST_MATRIX)
    if cost_matrix:
        matrix.update(cost_matrix)

    total = tn + fp + fn + tp
    weighted_cost = (
        fp * matrix["reject_good_cost"]
        + fn * matrix["approve_bad_cost"]
    )
    utility_total = (
        tn * matrix["correct_approve_utility"]
        + tp * matrix["correct_reject_utility"]
        - fp * matrix["reject_good_cost"]
        - fn * matrix["approve_bad_cost"]
    )

    avg_weighted_cost = (weighted_cost / total) if total else 0.0
    avg_utility = (utility_total / total) if total else 0.0

    return {
        "Risk-Weighted Cost": f"{weighted_cost:.2f}",
        "Average Risk-Weighted Cost": f"{avg_weighted_cost:.4f}",
        "Cost-Sensitive Utility": f"{utility_total:.2f}",
        "Average Utility per Applicant": f"{avg_utility:.4f}",
    }


def add_cost_metrics_to_frame(df, cost_matrix=None):
    if df.empty or not all(col in df.columns for col in CONFUSION_COLUMNS):
        return df

    matrix = dict(DEFAULT_COST_MATRIX)
    if cost_matrix:
        matrix.update(cost_matrix)

    updated = df.copy()
    for col in CONFUSION_COLUMNS:
        updated[col] = pd.to_numeric(updated[col], errors="coerce")

    weighted_cost = (
        updated["False Positives (Wrongly Rejected)"] * matrix["reject_good_cost"]
        + updated["False Negatives (Wrongly Approved)"] * matrix["approve_bad_cost"]
    )
    utility_total = (
        updated["True Negatives (Correct Approvals)"] * matrix["correct_approve_utility"]
        + updated["True Positives (Correct Rejections)"] * matrix["correct_reject_utility"]
        - updated["False Positives (Wrongly Rejected)"] * matrix["reject_good_cost"]
        - updated["False Negatives (Wrongly Approved)"] * matrix["approve_bad_cost"]
    )
    total = updated[CONFUSION_COLUMNS].sum(axis=1)

    updated["Risk-Weighted Cost"] = weighted_cost
    updated["Average Risk-Weighted Cost"] = np.where(total > 0, weighted_cost / total, 0.0)
    updated["Cost-Sensitive Utility"] = utility_total
    updated["Average Utility per Applicant"] = np.where(total > 0, utility_total / total, 0.0)
    return updated


def parse_temporal_series(series, explicit_format=None):
    candidate_formats = []
    if explicit_format:
        candidate_formats.append(explicit_format)
    candidate_formats.extend(fmt for fmt in COMMON_TEMPORAL_FORMATS if fmt not in candidate_formats)

    for fmt in candidate_formats:
        parsed = pd.to_datetime(series, format=fmt, errors="coerce")
        if not parsed.isna().all():
            return parsed

    return pd.to_datetime(series, errors="coerce")


def make_evaluation_split(df, config, dataset_info=None):
    dataset_info = dataset_info or {}
    eval_cfg = config.get("evaluation", {})

    split_mode = str(eval_cfg.get("split_mode", "stratified_random")).strip().lower()
    split_seed = int(eval_cfg.get("split_seed", 42))
    test_size = float(eval_cfg.get("test_size", 0.3))

    if not 0 < test_size < 1:
        raise ValueError(f"Invalid test_size={test_size}; expected a value strictly between 0 and 1.")

    split_meta = {
        "split_mode": split_mode,
        "split_seed": split_seed,
        "test_size": test_size,
        "train_size": 1.0 - test_size,
    }

    if split_mode == "temporal":
        temporal_column = eval_cfg.get("temporal_column") or dataset_info.get("temporal_column")
        if not temporal_column:
            raise ValueError("Temporal split requested, but no temporal_column is configured.")
        if temporal_column not in df.columns:
            raise ValueError(
                f"Temporal split requested, but column '{temporal_column}' is missing from the dataset."
            )

        explicit_format = eval_cfg.get("temporal_format") or dataset_info.get("temporal_format")
        parsed_time = parse_temporal_series(df[temporal_column], explicit_format=explicit_format)

        if parsed_time.isna().any():
            missing_count = int(parsed_time.isna().sum())
            raise ValueError(
                f"Temporal split could not parse {missing_count} rows in column '{temporal_column}'."
            )

        ordered = (
            pd.DataFrame({
                "row_idx": np.arange(len(df)),
                "parsed_time": parsed_time,
            })
            .sort_values(["parsed_time", "row_idx"], kind="mergesort")
            .reset_index(drop=True)
        )

        grouped = (
            ordered.groupby("parsed_time", sort=True)
            .size()
            .reset_index(name="count")
        )
        if len(grouped) < 2:
            raise ValueError(
                "Temporal split needs at least two distinct timestamps to form a strict out-of-sample split."
            )

        target_test_count = max(1, int(round(len(ordered) * test_size)))
        best_split_idx = None
        best_gap = None
        cumulative_test = 0

        # Choose the suffix of complete time periods whose size is closest to the
        # requested test fraction, without splitting the same month across train/test.
        for split_idx in range(len(grouped) - 1, 0, -1):
            cumulative_test += int(grouped.iloc[split_idx]["count"])
            gap = abs(cumulative_test - target_test_count)
            if best_gap is None or gap < best_gap:
                best_gap = gap
                best_split_idx = split_idx

        cutoff_time = grouped.iloc[best_split_idx]["parsed_time"]
        train_mask = ordered["parsed_time"] < cutoff_time
        test_mask = ~train_mask

        train_idx = ordered.loc[train_mask, "row_idx"].to_numpy(dtype=int)
        test_idx = ordered.loc[test_mask, "row_idx"].to_numpy(dtype=int)

        if len(train_idx) == 0 or len(test_idx) == 0:
            raise ValueError("Temporal split produced an empty train or test partition.")

        split_meta.update({
            "temporal_column": temporal_column,
            "temporal_format": explicit_format,
            "requested_test_size": test_size,
            "actual_test_size": len(test_idx) / len(ordered),
            "train_start": ordered["parsed_time"].iloc[0].strftime("%Y-%m-%d"),
            "train_end": ordered.loc[train_mask, "parsed_time"].iloc[-1].strftime("%Y-%m-%d"),
            "test_start": ordered.loc[test_mask, "parsed_time"].iloc[0].strftime("%Y-%m-%d"),
            "test_end": ordered["parsed_time"].iloc[-1].strftime("%Y-%m-%d"),
        })
        return train_idx, test_idx, split_meta

    all_indices = np.arange(len(df))
    stratify_labels = df["ground_truth"] if df["ground_truth"].nunique() > 1 else None
    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_size,
        random_state=split_seed,
        stratify=stratify_labels
    )
    return train_idx, test_idx, split_meta


def format_split_description(split_meta, train_count, test_count):
    split_mode = split_meta.get("split_mode", "stratified_random")
    if split_mode == "temporal":
        requested = split_meta.get("requested_test_size", split_meta.get("test_size", 0.3))
        actual = split_meta.get("actual_test_size", test_count / max(train_count + test_count, 1))
        return (
            "Evaluation split | "
            f"mode=temporal | column={split_meta.get('temporal_column')} | "
            f"requested_test_size={requested:.2f} | actual_test_size={actual:.2f} | "
            f"train={train_count} ({split_meta.get('train_start')}..{split_meta.get('train_end')}) | "
            f"test={test_count} ({split_meta.get('test_start')}..{split_meta.get('test_end')})"
        )

    return (
        "Evaluation split | "
        f"mode={split_mode} | seed={split_meta.get('split_seed', 42)} | "
        f"test_size={split_meta.get('test_size', 0.3):.2f} | train={train_count} | test={test_count}"
    )


def build_split_suffix(split_meta):
    split_mode = split_meta.get("split_mode", "stratified_random")
    test_pct = int(round(split_meta.get("test_size", 0.3) * PERCENT_SCALE))

    if split_mode == "stratified_random":
        split_seed = split_meta.get("split_seed", 42)
        if split_seed == 42 and test_pct == 30:
            return ""
        return f"_{split_mode}_seed{split_seed}_test{test_pct}"

    column = split_meta.get("temporal_column", "time")
    column = re.sub(r"[^A-Za-z0-9]+", "_", column).strip("_") or "time"
    actual_pct = int(round(split_meta.get("actual_test_size", split_meta.get("test_size", 0.3)) * PERCENT_SCALE))
    return f"_{split_mode}_{column}_test{actual_pct}"
