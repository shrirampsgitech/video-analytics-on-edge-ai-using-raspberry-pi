"""Orchestrates sequence generation end to end.

Stages:
  1. Load frame_manifest.csv and video_manifest.csv (must already have a
     'split' column from the preprocessing pipeline).
  2. Exclude configured classes (default: RoadAccidents).
  3. Build the sequence manifest: for every video, generate 16-frame
     sequences — 50% overlap for train, no overlap for val/test, capped at
     max_sequences_per_video.
  4. Write train_sequences.csv / val_sequences.csv / test_sequences.csv.
  5. Generate the sequence generation report.

No model/training code runs here — this only produces CSV manifests that
reference frame_manifest.csv via frame_indices.
"""

from __future__ import annotations

import logging

import pandas as pd

from preprocessing.sequence_config import SequenceGenerationConfig
from preprocessing.sequence_manifest import build_sequence_manifest, filter_excluded_classes, load_manifests
from preprocessing.sequence_report import generate_sequence_report

logger = logging.getLogger(__name__)


def run_sequence_pipeline(config: SequenceGenerationConfig) -> dict[str, pd.DataFrame]:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Stage 1/4: loading frame_manifest and video_manifest")
    frame_df, video_df = load_manifests(config.frame_manifest_path, config.video_manifest_path)

    logger.info("Stage 2/4: excluding classes %s", sorted(config.excluded_classes))
    frame_df, video_df, excluded_summary = filter_excluded_classes(frame_df, video_df, config.excluded_classes)
    if video_df.empty:
        raise ValueError("No videos remain after class exclusion")

    logger.info(
        "Stage 3/4: generating sequences (T=%d, train_stride=%d, eval_stride=%d, cap=%d)",
        config.sequence_length,
        config.train_stride,
        config.eval_stride,
        config.max_sequences_per_video,
    )
    sequence_df, video_stats = build_sequence_manifest(frame_df, video_df, config)
    if sequence_df.empty:
        raise ValueError("Sequence generation produced zero sequences")

    split_frames: dict[str, pd.DataFrame] = {}
    for split_name, path in config.split_paths.items():
        subset = sequence_df.loc[sequence_df["split"] == split_name].reset_index(drop=True)
        subset.to_csv(path, index=False)
        logger.info("Wrote %s (%d sequences)", path, len(subset))
        split_frames[split_name] = subset

    logger.info("Stage 4/4: generating sequence generation report")
    generate_sequence_report(sequence_df, video_stats, excluded_summary, config.report_path)

    return split_frames
