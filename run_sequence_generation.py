#!/usr/bin/env python
"""CLI entrypoint for sequence generation (frame_manifest/video_manifest -> train/val/test sequence CSVs).

Example:
    python run_sequence_generation.py
    python run_sequence_generation.py --sequence-length 16 --max-sequences-per-video 30
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from preprocessing.sequence_config import (
    DEFAULT_EVAL_STRIDE,
    DEFAULT_EXCLUDED_CLASSES,
    DEFAULT_MAX_SEQUENCES_PER_VIDEO,
    DEFAULT_SEQUENCE_LENGTH,
    DEFAULT_TRAIN_STRIDE,
    SequenceGenerationConfig,
)
from preprocessing.sequence_pipeline import run_sequence_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RetailEdge sequence generation")
    parser.add_argument("--frame-manifest", type=Path, default=Path("data/processed/frame_manifest.csv"))
    parser.add_argument("--video-manifest", type=Path, default=Path("data/processed/video_manifest.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/sequences"))
    parser.add_argument(
        "--report-path", type=Path, default=Path("data/processed/sequences/sequence_generation_report.md")
    )
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--train-stride", type=int, default=DEFAULT_TRAIN_STRIDE)
    parser.add_argument("--eval-stride", type=int, default=DEFAULT_EVAL_STRIDE)
    parser.add_argument("--max-sequences-per-video", type=int, default=DEFAULT_MAX_SEQUENCES_PER_VIDEO)
    parser.add_argument(
        "--excluded-classes",
        nargs="*",
        default=sorted(DEFAULT_EXCLUDED_CLASSES),
        help="Class labels to exclude entirely from sequence generation",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = SequenceGenerationConfig(
        frame_manifest_path=args.frame_manifest,
        video_manifest_path=args.video_manifest,
        output_dir=args.output_dir,
        report_path=args.report_path,
        sequence_length=args.sequence_length,
        train_stride=args.train_stride,
        eval_stride=args.eval_stride,
        max_sequences_per_video=args.max_sequences_per_video,
        excluded_classes=frozenset(args.excluded_classes),
    )

    run_sequence_pipeline(config)


if __name__ == "__main__":
    main()
