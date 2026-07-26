"""Orchestrates the full dataset preprocessing pipeline, end to end.

Stages:
  1. Discover class folders under raw_dir.
  2. Build the frame manifest (parse video_id/frame_index from filenames).
  3. Validate every frame image; drop corrupted ones from the manifest.
  4. Build the video manifest (frame counts + decision_label per video).
  5. Split videos into train/val/test without leakage.
  6. Write manifests, split files, and the preprocessing report.

No model training or feature extraction happens here — this only produces
CSV manifests that reference the existing image files.
"""

from __future__ import annotations

import logging

import pandas as pd

from preprocessing.config import PipelineConfig
from preprocessing.manifest import build_frame_manifest, build_video_manifest, discover_class_folders
from preprocessing.report import generate_report
from preprocessing.splitter import assert_no_leakage, split_videos
from preprocessing.validator import validate_frames

logger = logging.getLogger(__name__)


def run_pipeline(config: PipelineConfig) -> dict[str, pd.DataFrame]:
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    config.splits_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Stage 1/6: discovering class folders under %s", config.raw_dir)
    class_folders = discover_class_folders(config.raw_dir)

    logger.info("Stage 2/6: building frame manifest")
    raw_frame_manifest = build_frame_manifest(config.raw_dir, class_folders, config.image_extensions)
    if raw_frame_manifest.empty:
        raise ValueError(f"No frame images found under {config.raw_dir}")

    logger.info("Stage 3/6: validating frame images")
    frame_manifest, corrupted_frames = validate_frames(raw_frame_manifest, raw_dir=config.raw_dir, workers=config.workers)

    frame_manifest.to_csv(config.frame_manifest_path, index=False)
    logger.info("Wrote %s (%d rows)", config.frame_manifest_path, len(frame_manifest))

    if not corrupted_frames.empty:
        corrupted_frames.to_csv(config.corrupted_frames_path, index=False)
        logger.warning(
            "Wrote %s (%d corrupted frame(s) excluded from frame_manifest.csv)",
            config.corrupted_frames_path,
            len(corrupted_frames),
        )

    logger.info("Stage 4/6: building video manifest")
    video_manifest = build_video_manifest(frame_manifest, config.decision_label_map)
    if video_manifest.empty:
        raise ValueError("Video manifest is empty after validation — no valid frames to build videos from")

    logger.info("Stage 5/6: splitting videos into train/val/test (no leakage)")
    video_manifest = split_videos(video_manifest, config.split_ratios, config.seed)
    assert_no_leakage(video_manifest)

    video_manifest.to_csv(config.video_manifest_path, index=False)
    logger.info("Wrote %s (%d rows)", config.video_manifest_path, len(video_manifest))

    split_paths = config.split_paths
    for split_name, path in split_paths.items():
        split_subset = video_manifest.loc[video_manifest["split"] == split_name].drop(columns=["split"])
        split_subset.to_csv(path, index=False)
        logger.info("Wrote %s (%d videos)", path, len(split_subset))

    logger.info("Stage 6/6: generating preprocessing report")
    generate_report(frame_manifest, video_manifest, corrupted_frames, config.report_path)

    return {
        "frame_manifest": frame_manifest,
        "video_manifest": video_manifest,
        "corrupted_frames": corrupted_frames,
    }
