#!/usr/bin/env python
"""CLI entrypoint for the RetailEdge dataset preprocessing pipeline.

Example:
    python run_preprocessing.py
    python run_preprocessing.py --raw-dir dataset --workers 8
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from preprocessing.config import DEFAULT_RANDOM_SEED, DEFAULT_SPLIT_RATIOS, PipelineConfig
from preprocessing.pipeline import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RetailEdge dataset preprocessing")
    parser.add_argument("--raw-dir", type=Path, default=Path("dataset"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--report-path", type=Path, default=Path("data/processed/preprocessing_report.md"))
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=3,
        metavar=("TRAIN", "VAL", "TEST"),
        default=DEFAULT_SPLIT_RATIOS,
        help="Train/val/test split ratios, must sum to 1.0",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument("--workers", type=int, default=4, help="Parallel workers for image validation")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    config = PipelineConfig(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        splits_dir=args.splits_dir,
        report_path=args.report_path,
        split_ratios=tuple(args.ratios),
        seed=args.seed,
        workers=args.workers,
    )

    run_pipeline(config)


if __name__ == "__main__":
    main()
