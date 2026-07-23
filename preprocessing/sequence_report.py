"""Generates the sequence-generation report (data/processed/sequences/sequence_generation_report.md)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from preprocessing.sequence_builder import VideoSequenceStats

logger = logging.getLogger(__name__)


def generate_sequence_report(
    sequence_df: pd.DataFrame,
    video_stats: list[VideoSequenceStats],
    excluded_summary: dict,
    output_path: Path,
) -> str:
    stats_df = pd.DataFrame([vars(s) for s in video_stats])
    sections: list[str] = ["# RetailEdge Sequence Generation Report", ""]

    if excluded_summary["num_videos_excluded"]:
        sections += [
            "## Excluded classes",
            "",
            f"- Classes excluded: {excluded_summary['classes']}",
            f"- Videos excluded: {excluded_summary['num_videos_excluded']}",
            f"- Frames excluded: {excluded_summary['num_frames_excluded']}",
            "",
        ]

    sections += ["## Sequences per class per split", ""]
    per_class_split = sequence_df.groupby(["class_label", "split"]).size().unstack(fill_value=0)
    for split_name in ("train", "val", "test"):
        if split_name not in per_class_split.columns:
            per_class_split[split_name] = 0
    per_class_split["total"] = per_class_split[["train", "val", "test"]].sum(axis=1)
    sections += [per_class_split[["train", "val", "test", "total"]].to_markdown(), ""]

    sections += ["## Totals per split", ""]
    split_totals = sequence_df.groupby("split").size().rename("num_sequences").to_frame()
    sections += [split_totals.to_markdown(), ""]
    sections += [f"**Total sequences generated: {len(sequence_df)}**", ""]

    if not stats_df.empty:
        capped = stats_df.loc[stats_df["was_capped"]]
        sections += ["## Videos affected by the per-video sequence cap", ""]
        if capped.empty:
            sections += ["No video exceeded the per-video sequence cap.", ""]
        else:
            capped_view = capped[
                ["video_id", "class_label", "split", "windows_before_cap", "windows_after_cap"]
            ].sort_values("windows_before_cap", ascending=False)
            sections += [capped_view.to_markdown(index=False), ""]

        padded = stats_df.loc[stats_df["is_padded"]]
        sections += ["## Videos requiring cyclic-loop padding (fewer frames than sequence length)", ""]
        if padded.empty:
            sections += ["No video required padding — every video had at least `sequence_length` frames.", ""]
        else:
            padded_view = padded[["video_id", "class_label", "split", "available_frames"]]
            sections += [padded_view.to_markdown(index=False), ""]

    report_text = "\n".join(sections)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report_text, encoding="utf-8")
    logger.info("Sequence generation report written to %s", output_path)
    return report_text
