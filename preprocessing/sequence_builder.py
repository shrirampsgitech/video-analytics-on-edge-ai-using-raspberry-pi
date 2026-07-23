"""Core windowing logic: turns one video's ordered frame_index list into sequence records.

A sequence is represented by its explicit list of frame_index values (not a
start index + arithmetic stride), so it stays correct even if a video has
gaps in frame_index (e.g. a corrupted frame was removed upstream) or is
short enough to require cyclic-loop padding.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from preprocessing.sequence_config import SequenceGenerationConfig

SEQUENCE_COLUMNS = [
    "sequence_id",
    "video_id",
    "class_label",
    "split",
    "num_frames",
    "frame_indices",
    "is_padded",
    "window_density",
]


@dataclass
class VideoSequenceStats:
    video_id: str
    class_label: str
    split: str
    available_frames: int
    windows_before_cap: int
    windows_after_cap: int
    was_capped: bool
    is_padded: bool


def generate_window_starts(num_frames: int, sequence_length: int, stride: int) -> list[int]:
    """Ordinal (0-indexed) start positions for full-length windows. Empty if num_frames < sequence_length."""
    if num_frames < sequence_length:
        return []
    last_start = num_frames - sequence_length
    return list(range(0, last_start + 1, stride))


def cap_windows(starts: list[int], max_count: int) -> list[int]:
    """Cap to at most max_count windows, keeping them evenly spread across the video.

    Deterministic (no RNG) so re-running produces identical manifests. May
    return slightly fewer than max_count after deduplicating rounded
    positions — it's an upper bound, not an exact quota.
    """
    if max_count <= 0 or len(starts) <= max_count:
        return starts
    positions = np.linspace(0, len(starts) - 1, num=max_count)
    keep_indices = sorted(set(int(round(p)) for p in positions))
    return [starts[i] for i in keep_indices]


def build_video_sequences(
    video_id: str,
    class_label: str,
    split: str,
    ordered_frame_indices: list[int],
    config: SequenceGenerationConfig,
) -> tuple[list[dict], VideoSequenceStats]:
    """Generate all sequence records for one video, plus stats about how they were derived."""
    num_frames = len(ordered_frame_indices)
    sequence_length = config.sequence_length
    stride = config.train_stride if split == "train" else config.eval_stride
    density = "dense" if split == "train" else "sparse"

    if num_frames >= sequence_length:
        starts_before_cap = generate_window_starts(num_frames, sequence_length, stride)
        starts = cap_windows(starts_before_cap, config.max_sequences_per_video)

        records = [
            {
                "video_id": video_id,
                "class_label": class_label,
                "split": split,
                "num_frames": sequence_length,
                "frame_indices": "|".join(str(idx) for idx in ordered_frame_indices[s : s + sequence_length]),
                "is_padded": False,
                "window_density": density,
            }
            for s in starts
        ]
        stats = VideoSequenceStats(
            video_id=video_id,
            class_label=class_label,
            split=split,
            available_frames=num_frames,
            windows_before_cap=len(starts_before_cap),
            windows_after_cap=len(starts),
            was_capped=len(starts_before_cap) > len(starts),
            is_padded=False,
        )
        return records, stats

    # Defensive path: no video in the current dataset triggers this (the
    # dataset's minimum frame count equals sequence_length), but a video
    # shorter than sequence_length is handled by cyclically looping its
    # frames rather than freeze-padding on the last frame, so the model
    # never sees an artificially static clip.
    looped_indices = [ordered_frame_indices[i % num_frames] for i in range(sequence_length)]
    record = {
        "video_id": video_id,
        "class_label": class_label,
        "split": split,
        "num_frames": sequence_length,
        "frame_indices": "|".join(str(idx) for idx in looped_indices),
        "is_padded": True,
        "window_density": density,
    }
    stats = VideoSequenceStats(
        video_id=video_id,
        class_label=class_label,
        split=split,
        available_frames=num_frames,
        windows_before_cap=1,
        windows_after_cap=1,
        was_capped=False,
        is_padded=True,
    )
    return [record], stats
