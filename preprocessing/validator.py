"""Detects corrupted / unreadable frame images so they never reach a split.

Frame paths in the manifest are relative to raw_dir (portable, see
preprocessing/manifest.py) -- this module joins raw_dir back on only to
actually open each file for validation; the manifest itself is never
rewritten to hold absolute paths.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, UnidentifiedImageError

logger = logging.getLogger(__name__)

CORRUPTED_FRAME_COLUMNS = ["frame_path", "video_id", "class_label", "frame_index", "error"]


def _check_image(frame_path: str) -> str | None:
    """Return None if the image is readable, otherwise a short error description.

    Runs in a worker process, so it must not depend on shared state.
    PIL's verify() catches structural corruption but leaves the file handle
    unusable and misses some truncated-data cases, so we re-open and fully
    decode the image as a second, independent check.
    """
    try:
        with Image.open(frame_path) as img:
            img.verify()
        with Image.open(frame_path) as img:
            img.load()
        return None
    except (OSError, UnidentifiedImageError, SyntaxError, ValueError) as exc:
        return f"{type(exc).__name__}: {exc}"


def validate_frames(
    frame_manifest: pd.DataFrame,
    raw_dir: Path,
    workers: int = 4,
    log_every: int = 5000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check every frame in the manifest for corruption.

    `frame_manifest["frame_path"]` is relative to `raw_dir` (see
    `build_frame_manifest`) -- `raw_dir` is joined on here only to actually
    open each file for validation. The stored `frame_path` values
    themselves pass through unchanged (still relative) in both returned
    DataFrames; only this function's internal open-for-validation step
    needs a full path.

    Returns (valid_frame_manifest, corrupted_frames_df). The valid manifest
    keeps the original column order; corrupted_frames_df additionally carries
    the error message for each bad file.
    """
    if frame_manifest.empty:
        return frame_manifest.copy(), pd.DataFrame(columns=CORRUPTED_FRAME_COLUMNS)

    full_paths = [str(raw_dir / p) for p in frame_manifest["frame_path"]]
    total = len(full_paths)
    errors: list[str | None] = [None] * total

    logger.info("Validating %d frame images with %d worker process(es)...", total, workers)
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for i, error in enumerate(executor.map(_check_image, full_paths, chunksize=200)):
            errors[i] = error
            if (i + 1) % log_every == 0:
                logger.info("Validated %d/%d frames", i + 1, total)

    is_valid = pd.Series(errors, index=frame_manifest.index).isna()

    valid_frames = frame_manifest.loc[is_valid].reset_index(drop=True)
    corrupted_frames = frame_manifest.loc[~is_valid].copy()
    corrupted_frames["error"] = pd.Series(errors, index=frame_manifest.index).loc[~is_valid]
    corrupted_frames = corrupted_frames.reset_index(drop=True)

    logger.info(
        "Validation complete: %d valid, %d corrupted/unreadable",
        len(valid_frames),
        len(corrupted_frames),
    )
    return valid_frames, corrupted_frames
