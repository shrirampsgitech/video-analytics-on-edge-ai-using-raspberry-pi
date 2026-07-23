"""Loads frame/video manifests, applies class exclusion, and assembles the sequence manifest."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from preprocessing.sequence_builder import SEQUENCE_COLUMNS, VideoSequenceStats, build_video_sequences
from preprocessing.sequence_config import SequenceGenerationConfig

logger = logging.getLogger(__name__)


def load_manifests(frame_manifest_path: Path, video_manifest_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not frame_manifest_path.is_file():
        raise FileNotFoundError(f"frame_manifest not found: {frame_manifest_path}")
    if not video_manifest_path.is_file():
        raise FileNotFoundError(f"video_manifest not found: {video_manifest_path}")

    frame_df = pd.read_csv(frame_manifest_path)
    video_df = pd.read_csv(video_manifest_path)

    missing_split = video_df["split"].isna().sum() if "split" in video_df.columns else len(video_df)
    if missing_split:
        raise ValueError(
            f"{missing_split} video(s) have no 'split' assignment — run the split stage before sequence generation"
        )
    return frame_df, video_df


def filter_excluded_classes(
    frame_df: pd.DataFrame,
    video_df: pd.DataFrame,
    excluded_classes: frozenset[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Drop excluded classes from both manifests; return filtered frames + a summary for reporting."""
    excluded_video_mask = video_df["class_label"].isin(excluded_classes)
    excluded_summary = {
        "classes": sorted(excluded_classes),
        "num_videos_excluded": int(excluded_video_mask.sum()),
        "num_frames_excluded": int(
            video_df.loc[excluded_video_mask, "number_of_frames"].sum() if excluded_video_mask.any() else 0
        ),
    }
    if excluded_summary["num_videos_excluded"]:
        logger.info(
            "Excluding classes %s: %d video(s), %d frame(s)",
            excluded_summary["classes"],
            excluded_summary["num_videos_excluded"],
            excluded_summary["num_frames_excluded"],
        )

    filtered_video_df = video_df.loc[~excluded_video_mask].reset_index(drop=True)
    filtered_frame_df = frame_df.loc[~frame_df["class_label"].isin(excluded_classes)].reset_index(drop=True)
    return filtered_frame_df, filtered_video_df, excluded_summary


def build_sequence_manifest(
    frame_df: pd.DataFrame,
    video_df: pd.DataFrame,
    config: SequenceGenerationConfig,
) -> tuple[pd.DataFrame, list[VideoSequenceStats]]:
    """Generate sequences for every video in video_df. Returns (sequence_df, per-video stats)."""
    frames_by_video = {
        video_id: group.sort_values("frame_index")["frame_index"].tolist()
        for video_id, group in frame_df.groupby("video_id")
    }

    all_records: list[dict] = []
    all_stats: list[VideoSequenceStats] = []

    for row in video_df.itertuples(index=False):
        video_id = row.video_id
        ordered_frame_indices = frames_by_video.get(video_id)
        if not ordered_frame_indices:
            logger.warning("Video '%s' has no frames in frame_manifest — skipping", video_id)
            continue

        records, stats = build_video_sequences(
            video_id=video_id,
            class_label=row.class_label,
            split=row.split,
            ordered_frame_indices=ordered_frame_indices,
            config=config,
        )
        for i, record in enumerate(records):
            record["sequence_id"] = f"{video_id}__seq{i:03d}"
        all_records.extend(records)
        all_stats.append(stats)

    sequence_df = pd.DataFrame.from_records(all_records, columns=SEQUENCE_COLUMNS)
    return sequence_df, all_stats
