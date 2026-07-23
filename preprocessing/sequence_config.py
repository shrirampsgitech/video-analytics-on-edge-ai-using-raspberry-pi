"""Configuration for the sequence-generation stage (frame_manifest -> train/val/test sequence CSVs)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

# Finalized design (see conversation record / data/README.md):
#   T = 16 frames/sequence — the minimum frame count of any video in the
#   dataset, so no video requires padding today.
DEFAULT_SEQUENCE_LENGTH = 16
DEFAULT_TRAIN_STRIDE = DEFAULT_SEQUENCE_LENGTH // 2  # 50% overlap
DEFAULT_EVAL_STRIDE = DEFAULT_SEQUENCE_LENGTH  # no overlap
DEFAULT_MAX_SEQUENCES_PER_VIDEO = 30
DEFAULT_EXCLUDED_CLASSES: frozenset[str] = frozenset({"RoadAccidents"})


@dataclass(frozen=True)
class SequenceGenerationConfig:
    frame_manifest_path: Path = Path("data/processed/frame_manifest.csv")
    video_manifest_path: Path = Path("data/processed/video_manifest.csv")
    output_dir: Path = Path("data/processed/sequences")
    report_path: Path = Path("data/processed/sequences/sequence_generation_report.md")

    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    train_stride: int = DEFAULT_TRAIN_STRIDE
    eval_stride: int = DEFAULT_EVAL_STRIDE
    max_sequences_per_video: int = DEFAULT_MAX_SEQUENCES_PER_VIDEO
    excluded_classes: frozenset[str] = field(default_factory=lambda: DEFAULT_EXCLUDED_CLASSES)

    @property
    def split_paths(self) -> dict[str, Path]:
        return {
            "train": self.output_dir / "train_sequences.csv",
            "val": self.output_dir / "val_sequences.csv",
            "test": self.output_dir / "test_sequences.csv",
        }
