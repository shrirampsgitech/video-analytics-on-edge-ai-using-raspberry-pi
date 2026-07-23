"""Generates the human-readable preprocessing report (data/processed/preprocessing_report.md)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


def generate_report(
    frame_manifest: pd.DataFrame,
    video_manifest: pd.DataFrame,
    corrupted_frames: pd.DataFrame,
    output_path: Path,
) -> str:
    """Build a markdown report and write it to output_path. Returns the report text."""
    sections: list[str] = ["# RetailEdge Dataset Preprocessing Report", ""]

    sections += ["## Videos and frames per class", ""]
    per_class = (
        video_manifest.groupby("class_label")
        .agg(num_videos=("video_id", "count"), num_frames=("number_of_frames", "sum"))
        .sort_values("num_frames", ascending=False)
    )
    sections += [per_class.to_markdown(), ""]

    sections += ["## Decision label distribution", ""]
    per_decision = video_manifest.groupby("decision_label").agg(
        num_videos=("video_id", "count"), num_frames=("number_of_frames", "sum")
    )
    sections += [per_decision.to_markdown(), ""]

    unmapped_mask = video_manifest["decision_label"] == "unmapped"
    if unmapped_mask.any():
        unmapped_classes = sorted(video_manifest.loc[unmapped_mask, "class_label"].unique())
        sections += [
            f"**WARNING:** the following classes have no `decision_label` mapping in "
            f"`preprocessing/config.py` and are tagged `unmapped`: {unmapped_classes}. "
            f"Resolve this before the split is used for training.",
            "",
        ]

    sections += ["## Split statistics — videos per class", ""]
    split_video_counts = (
        video_manifest.groupby(["class_label", "split"]).size().unstack(fill_value=0)
    )
    for split_name in ("train", "val", "test"):
        if split_name not in split_video_counts.columns:
            split_video_counts[split_name] = 0
    sections += [split_video_counts[["train", "val", "test"]].to_markdown(), ""]

    sections += ["## Split statistics — frames per class", ""]
    split_frame_counts = (
        video_manifest.groupby(["class_label", "split"])["number_of_frames"]
        .sum()
        .unstack(fill_value=0)
    )
    for split_name in ("train", "val", "test"):
        if split_name not in split_frame_counts.columns:
            split_frame_counts[split_name] = 0
    sections += [split_frame_counts[["train", "val", "test"]].to_markdown(), ""]

    total_scanned = len(frame_manifest) + len(corrupted_frames)
    sections += [
        "## Data integrity",
        "",
        f"- Total frame files scanned: {total_scanned}",
        f"- Valid frames: {len(frame_manifest)}",
        f"- Corrupted/unreadable frames: {len(corrupted_frames)} "
        f"({'see corrupted_frames.csv' if len(corrupted_frames) else 'none found'})",
        "",
    ]

    report_text = "\n".join(sections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Report written to %s", output_path)
    return report_text
