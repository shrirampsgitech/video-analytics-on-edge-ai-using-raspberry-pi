"""Video-level train/val/test split — the entire video's frames move together.

Splitting is done per class_label (stratified) so every class is represented
proportionally in every split, but the unit being shuffled and assigned is
always video_id, never an individual frame. This is what prevents frames
from the same source video leaking across splits.
"""

from __future__ import annotations

import logging
import random

import pandas as pd

from preprocessing.config import MIN_VIDEOS_FOR_FULL_SPLIT

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")


def split_videos(
    video_manifest: pd.DataFrame,
    ratios: tuple[float, float, float],
    seed: int,
) -> pd.DataFrame:
    train_ratio, val_ratio, _test_ratio = ratios
    if abs(sum(ratios) - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {ratios}")

    rng = random.Random(seed)
    assignments: dict[str, str] = {}

    for class_label, group in video_manifest.groupby("class_label"):
        video_ids = group["video_id"].tolist()
        rng.shuffle(video_ids)
        n = len(video_ids)

        n_train = round(n * train_ratio)
        n_train = min(n_train, n)
        n_val = round(n * val_ratio)
        n_val = min(n_val, n - n_train)
        n_test = n - n_train - n_val

        if n < MIN_VIDEOS_FOR_FULL_SPLIT:
            logger.warning(
                "Class '%s' has only %d video(s) — too few for a reliable "
                "train/val/test split (got train=%d, val=%d, test=%d). "
                "Consider k-fold cross-validation for this class instead.",
                class_label, n, n_train, n_val, n_test,
            )

        for vid in video_ids[:n_train]:
            assignments[vid] = "train"
        for vid in video_ids[n_train : n_train + n_val]:
            assignments[vid] = "val"
        for vid in video_ids[n_train + n_val :]:
            assignments[vid] = "test"

    result = video_manifest.copy()
    result["split"] = result["video_id"].map(assignments)
    return result


def assert_no_leakage(split_video_manifest: pd.DataFrame) -> None:
    """Defensive check: no video_id may appear in more than one split."""
    counts = split_video_manifest.groupby("video_id")["split"].nunique()
    leaking = counts[counts > 1]
    if not leaking.empty:
        raise AssertionError(
            f"Data leakage detected: {len(leaking)} video_id(s) assigned to multiple splits: "
            f"{leaking.index.tolist()[:10]}"
        )
