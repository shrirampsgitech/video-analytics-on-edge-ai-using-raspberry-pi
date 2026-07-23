"""Central configuration for the RetailEdge dataset preprocessing pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Frame filenames look like "<video_id>_<frame_index>.<ext>", e.g.
# "Shoplifting045_x264_1230.png" -> video_id="Shoplifting045_x264", frame_index=1230
IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png"})

# class_label -> decision_label ("discard" / "store" / "upload").
# Classes not present here are tagged "unmapped" rather than guessed at —
# see data/README.md for the rationale behind each mapping.
DECISION_LABEL_MAP: dict[str, str] = {
    "NormalVideos": "discard",
    "Vandalism": "store",
    "Stealing": "upload",
    "Shoplifting": "upload",
    "Fighting": "upload",
    "Robbery": "upload",
    "Burglary": "upload",
    # "RoadAccidents" intentionally omitted: not in scope for indoor retail
    # surveillance. Left unmapped so it surfaces in the report instead of
    # being silently included or dropped.
}

DEFAULT_SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)  # train, val, test
DEFAULT_RANDOM_SEED = 42

# A video needs at least this many videos in its class to receive a non-empty
# val AND test split under DEFAULT_SPLIT_RATIOS; below this, split_videos()
# logs a warning instead of silently producing empty splits.
MIN_VIDEOS_FOR_FULL_SPLIT = 7


@dataclass(frozen=True)
class PipelineConfig:
    raw_dir: Path = Path("dataset")
    processed_dir: Path = Path("data/processed")
    splits_dir: Path = Path("data/splits")
    report_path: Path = Path("data/processed/preprocessing_report.md")
    image_extensions: frozenset[str] = field(default_factory=lambda: IMAGE_EXTENSIONS)
    decision_label_map: dict[str, str] = field(default_factory=lambda: dict(DECISION_LABEL_MAP))
    split_ratios: tuple[float, float, float] = DEFAULT_SPLIT_RATIOS
    seed: int = DEFAULT_RANDOM_SEED
    workers: int = 4

    @property
    def frame_manifest_path(self) -> Path:
        return self.processed_dir / "frame_manifest.csv"

    @property
    def video_manifest_path(self) -> Path:
        return self.processed_dir / "video_manifest.csv"

    @property
    def corrupted_frames_path(self) -> Path:
        return self.processed_dir / "corrupted_frames.csv"

    @property
    def split_paths(self) -> dict[str, Path]:
        return {
            "train": self.splits_dir / "train.csv",
            "val": self.splits_dir / "val.csv",
            "test": self.splits_dir / "test.csv",
        }
