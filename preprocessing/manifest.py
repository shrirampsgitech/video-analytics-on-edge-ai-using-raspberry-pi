"""Builds the frame-level and video-level manifests from the raw class folders."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Iterable

import pandas as pd

logger = logging.getLogger(__name__)

# Matches "<video_id>_<frame_index>" where video_id itself may contain
# underscores (e.g. "Shoplifting045_x264"), so we anchor on the *last*
# underscore-separated integer segment rather than a fixed prefix shape.
_FRAME_STEM_PATTERN = re.compile(r"^(?P<video_id>.+)_(?P<frame_index>\d+)$")

FRAME_MANIFEST_COLUMNS = ["frame_path", "video_id", "class_label", "frame_index"]
VIDEO_MANIFEST_COLUMNS = ["video_id", "class_label", "number_of_frames", "decision_label"]


def discover_class_folders(raw_dir: Path) -> list[str]:
    """Return every immediate subdirectory of raw_dir, treated as a class label."""
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    classes = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    if not classes:
        raise ValueError(f"No class subfolders found under {raw_dir}")

    logger.info("Discovered %d class folders: %s", len(classes), classes)
    return classes


def parse_frame_filename(filename: str) -> tuple[str, int] | None:
    """Parse "<video_id>_<frame_index>.<ext>" -> (video_id, frame_index), or None if malformed."""
    stem = Path(filename).stem
    match = _FRAME_STEM_PATTERN.match(stem)
    if match is None:
        return None
    return match.group("video_id"), int(match.group("frame_index"))


def build_frame_manifest(
    raw_dir: Path,
    class_folders: Iterable[str],
    image_extensions: frozenset[str],
) -> pd.DataFrame:
    """Scan every class folder and produce one row per frame image found.

    `frame_path` is stored as a POSIX-style path *relative to raw_dir*
    (e.g. "Burglary/Burglary005_x264_0.png"), never an absolute path.
    Frame manifests are meant to be portable across machines and platforms
    -- absolute paths captured on whichever machine happened to run
    preprocessing (e.g. "C:/Users/.../dataset/...") are meaningless on any
    other machine, including Kaggle or a Raspberry Pi. Consumers (see
    `training/dataset.py`) reconstruct the real path by joining this
    relative path onto their own local `raw_dataset_root`, which differs
    per environment but is never baked into the manifest itself.
    """
    records: list[dict] = []
    skipped = 0

    for class_label in class_folders:
        class_dir = raw_dir / class_label
        class_frame_count = 0
        for file_path in sorted(class_dir.iterdir()):
            if not file_path.is_file() or file_path.suffix.lower() not in image_extensions:
                continue
            parsed = parse_frame_filename(file_path.name)
            if parsed is None:
                skipped += 1
                logger.warning("Skipping unparseable filename: %s", file_path)
                continue
            video_id, frame_index = parsed
            records.append(
                {
                    "frame_path": file_path.relative_to(raw_dir).as_posix(),
                    "video_id": video_id,
                    "class_label": class_label,
                    "frame_index": frame_index,
                }
            )
            class_frame_count += 1
        logger.info("Class '%s': %d frames discovered", class_label, class_frame_count)

    if skipped:
        logger.warning("%d file(s) skipped due to unparseable filenames", skipped)

    frame_manifest = pd.DataFrame.from_records(records, columns=FRAME_MANIFEST_COLUMNS)
    frame_manifest = frame_manifest.sort_values(["class_label", "video_id", "frame_index"])
    return frame_manifest.reset_index(drop=True)


def build_video_manifest(
    frame_manifest: pd.DataFrame,
    decision_label_map: dict[str, str],
) -> pd.DataFrame:
    """Group the (validated) frame manifest into one row per video."""
    if frame_manifest.empty:
        return pd.DataFrame(columns=VIDEO_MANIFEST_COLUMNS)

    grouped = frame_manifest.groupby(["video_id", "class_label"], as_index=False).agg(
        number_of_frames=("frame_path", "count")
    )
    grouped["decision_label"] = grouped["class_label"].map(decision_label_map).fillna("unmapped")

    unmapped_classes = sorted(grouped.loc[grouped["decision_label"] == "unmapped", "class_label"].unique())
    if unmapped_classes:
        logger.warning(
            "Class(es) with no decision_label mapping (tagged 'unmapped'): %s", unmapped_classes
        )

    return grouped.sort_values(["class_label", "video_id"]).reset_index(drop=True)
