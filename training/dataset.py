"""Turns one sequence-manifest row into a single (clip_tensor, label_index) training sample.

This module is deliberately the smallest possible unit: given a split's
`*_sequences.csv`, `frame_manifest.csv`, and `labels.json`, it knows how to
produce exactly one correctly-shaped, correctly-normalized sample. It has no
opinion about batching, shuffling, augmentation, or how many samples get
combined into an epoch — that's `training/data_pipeline.py`'s job, built on
top of this class.

No TensorFlow dependency is used here on purpose: image decode/resize is
done with Pillow (already a project dependency, used the same way in
`preprocessing/validator.py`), and samples are returned as plain NumPy
arrays. That keeps this module testable with a single sample in isolation,
with no TF graph/eager context required, and keeps the "independent of
model training" requirement literal rather than aspirational.

Path portability: `frame_manifest.csv`'s `frame_path` column stores paths
*relative to the raw dataset root* (e.g. "Burglary/Burglary005_x264_0.png"),
never absolute -- see `preprocessing/manifest.py`. This class reconstructs
the real, openable path as `raw_dataset_root / frame_path` (a required
constructor argument), so the same manifest works unchanged on Windows,
Linux, Kaggle, Docker, or a Raspberry Pi -- only `raw_dataset_root` differs
per environment, never the manifest or any code path here.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError

from training.config import TrainingConfig

logger = logging.getLogger(__name__)

_REQUIRED_SEQUENCE_COLUMNS = {"sequence_id", "video_id", "class_label", "num_frames", "frame_indices"}
_REQUIRED_FRAME_COLUMNS = {"frame_path", "video_id", "frame_index"}


class SequenceDataset:
    """Resolves one split's sequence manifest into (clip_tensor, label_index) samples.

    Supports the standard Python sequence protocol (`len(ds)`, `ds[i]`), so
    it can be iterated directly or wrapped by any higher-level pipeline
    (e.g. `tf.data.Dataset.from_generator`) without this class knowing
    anything about that wrapper.

    Attributes:
        split: Which split this instance was built from ("train"/"val"/"test").
        frame_height, frame_width, num_channels: Output clip spatial shape.
        label_to_index: class_label -> integer index, loaded from or written
            to `labels.json` (see `_load_or_create_label_mapping`).
        index_to_label: The inverse of `label_to_index`.
    """

    VALID_SPLITS = ("train", "val", "test")

    def __init__(
        self,
        sequences_csv_path: Path,
        frame_manifest_path: Path,
        labels_path: Path,
        raw_dataset_root: Path,
        split: str,
        frame_height: int,
        frame_width: int,
        num_channels: int = 3,
        verify_frames_on_init: bool = True,
    ) -> None:
        """
        Args:
            sequences_csv_path: Path to one of train/val/test_sequences.csv.
            frame_manifest_path: Path to frame_manifest.csv (frame_path,
                video_id, frame_index, class_label).
            labels_path: Path to the canonical, run-independent labels.json.
            raw_dataset_root: Root directory the raw extracted-frame images
                live under. frame_manifest.csv's `frame_path` values are
                relative to this root (e.g. "Burglary/Burglary005_x264_0.png");
                every actual file path used to open an image is computed as
                `raw_dataset_root / frame_path`, never read from the
                manifest directly.
            split: One of "train", "val", "test". Only "train" is permitted
                to create labels.json when it doesn't exist yet — see
                `_load_or_create_label_mapping` for why.
            frame_height, frame_width: Target per-frame resize dimensions
                (must match the MoViNet-A0 input the model was built for).
            num_channels: Expected output channel count (3 for RGB).
            verify_frames_on_init: If True (default), eagerly check that
                every frame referenced by the manifest exists in
                frame_manifest.csv and on disk, failing fast at
                construction time rather than mid-epoch. Disable only for
                quick, repeated construction in tests against known-good data.

        Raises:
            ValueError: split is invalid, or a manifest is malformed/empty.
            FileNotFoundError: A manifest file, or a referenced frame image,
                does not exist.
            KeyError: A required frame image is missing from frame_manifest.csv.
        """
        if split not in self.VALID_SPLITS:
            raise ValueError(f"split must be one of {self.VALID_SPLITS}, got {split!r}")

        self.split = split
        self.frame_height = frame_height
        self.frame_width = frame_width
        self.num_channels = num_channels
        self.raw_dataset_root = raw_dataset_root
        self._labels_path = labels_path

        self._sequence_df = self._load_sequence_manifest(sequences_csv_path)
        self._frame_lookup = self._build_frame_lookup(frame_manifest_path, raw_dataset_root)

        if verify_frames_on_init:
            self._verify_frames_exist()

        self.label_to_index = self._load_or_create_label_mapping()
        self.index_to_label = {index: label for label, index in self.label_to_index.items()}

        logger.info(
            "Loaded %s split: %d sequences, %d classes",
            self.split,
            len(self),
            self.num_classes,
        )

    @classmethod
    def from_config(cls, config: TrainingConfig, split: str, verify_frames_on_init: bool = True) -> "SequenceDataset":
        """Convenience constructor that pulls every path/shape value from a TrainingConfig."""
        split_to_path = {
            "train": config.train_sequences_path,
            "val": config.val_sequences_path,
            "test": config.test_sequences_path,
        }
        if split not in split_to_path:
            raise ValueError(f"split must be one of {tuple(split_to_path)}, got {split!r}")

        return cls(
            sequences_csv_path=split_to_path[split],
            frame_manifest_path=config.frame_manifest_path,
            labels_path=config.labels_path,
            raw_dataset_root=config.raw_dataset_root_path,
            split=split,
            frame_height=config.frame_height,
            frame_width=config.frame_width,
            num_channels=config.num_channels,
            verify_frames_on_init=verify_frames_on_init,
        )

    # ------------------------------------------------------------------
    # Manifest loading
    # ------------------------------------------------------------------
    @staticmethod
    def _load_sequence_manifest(path: Path) -> pd.DataFrame:
        if not path.is_file():
            raise FileNotFoundError(f"Sequence manifest not found: {path}")

        df = pd.read_csv(path)
        missing = _REQUIRED_SEQUENCE_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Sequence manifest {path} is missing required column(s): {sorted(missing)}")
        if df.empty:
            raise ValueError(f"Sequence manifest {path} contains zero sequences")

        return df.reset_index(drop=True)

    @staticmethod
    def _build_frame_lookup(path: Path, raw_dataset_root: Path) -> dict[tuple[str, int], str]:
        """Builds a (video_id, frame_index) -> full_path lookup from frame_manifest.csv.

        Each manifest row's `frame_path` is relative (see module docstring);
        the full, openable path is computed once here as
        `raw_dataset_root / frame_path`, not re-joined on every access.
        """
        if not path.is_file():
            raise FileNotFoundError(f"frame_manifest not found: {path}")

        frame_df = pd.read_csv(path)
        missing = _REQUIRED_FRAME_COLUMNS - set(frame_df.columns)
        if missing:
            raise ValueError(f"frame_manifest {path} is missing required column(s): {sorted(missing)}")

        return {
            (row.video_id, int(row.frame_index)): str(raw_dataset_root / row.frame_path)
            for row in frame_df.itertuples(index=False)
        }

    # ------------------------------------------------------------------
    # Frame existence verification (fail fast, not mid-epoch)
    # ------------------------------------------------------------------
    def _iter_required_frame_keys(self):
        """Yields every unique (video_id, frame_index) this manifest's sequences reference."""
        seen: set[tuple[str, int]] = set()
        for video_id, frame_indices in zip(self._sequence_df["video_id"], self._sequence_df["frame_indices"]):
            for token in str(frame_indices).split("|"):
                key = (video_id, int(token))
                if key not in seen:
                    seen.add(key)
                    yield key

    def _verify_frames_exist(self) -> None:
        required_keys = list(self._iter_required_frame_keys())

        missing_from_manifest = [key for key in required_keys if key not in self._frame_lookup]
        if missing_from_manifest:
            preview = missing_from_manifest[:5]
            raise KeyError(
                f"{len(missing_from_manifest)} (video_id, frame_index) pair(s) referenced by "
                f"'{self.split}' sequences are missing from frame_manifest.csv, e.g. {preview}"
            )

        missing_on_disk = [key for key in required_keys if not Path(self._frame_lookup[key]).is_file()]
        if missing_on_disk:
            preview_paths = [self._frame_lookup[key] for key in missing_on_disk[:5]]
            raise FileNotFoundError(
                f"{len(missing_on_disk)} frame file(s) referenced by '{self.split}' sequences are "
                f"missing on disk, e.g. {preview_paths}"
            )

        logger.info("Verified %d unique frame file(s) for '%s' split", len(required_keys), self.split)

    # ------------------------------------------------------------------
    # Label mapping
    # ------------------------------------------------------------------
    def _load_or_create_label_mapping(self) -> dict[str, int]:
        """Loads labels.json if present, otherwise creates it (train split only).

        labels.json must be created from the 'train' split specifically, not
        whichever split happens to be constructed first: some classes in
        this project have zero sequences in the test split by design (a
        handful of classes only had 5 source videos each, so the 70/15/15
        video-level split leaves them with no test videos at all). If
        labels.json were built from an arbitrary split, those classes could
        silently be missing from the label mapping used by every checkpoint.
        The train split's video-level split guarantees every class present
        in the dataset gets at least one training video, so it's the only
        safe source for the canonical mapping.
        """
        classes_in_this_split = set(self._sequence_df["class_label"].unique())

        if self._labels_path.is_file():
            raw_mapping = json.loads(self._labels_path.read_text(encoding="utf-8"))
            mapping = {str(label): int(index) for label, index in raw_mapping.items()}

            unknown_classes = classes_in_this_split - set(mapping)
            if unknown_classes:
                raise ValueError(
                    f"labels.json at {self._labels_path} has no index for class(es) "
                    f"{sorted(unknown_classes)} found in the '{self.split}' split. Delete "
                    f"labels.json and reconstruct SequenceDataset(split='train') first so the "
                    f"mapping is (re)built from the full class set."
                )
            return mapping

        if self.split != "train":
            raise FileNotFoundError(
                f"labels.json not found at {self._labels_path}. It can only be created from the "
                f"'train' split (the only split guaranteed to contain every class). Construct "
                f"SequenceDataset(split='train', ...) once before loading '{self.split}'."
            )

        mapping = {label: index for index, label in enumerate(sorted(classes_in_this_split))}
        self._labels_path.parent.mkdir(parents=True, exist_ok=True)
        self._labels_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
        logger.info("Created %s with %d class(es): %s", self._labels_path, len(mapping), mapping)
        return mapping

    @property
    def num_classes(self) -> int:
        return len(self.label_to_index)

    @property
    def class_names(self) -> list[str]:
        """Class labels ordered by their integer index (index 0 first)."""
        return [self.index_to_label[i] for i in range(self.num_classes)]

    # ------------------------------------------------------------------
    # Sample loading
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._sequence_df)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        """Returns one (clip_tensor, label_index) sample.

        clip_tensor has shape (num_frames, frame_height, frame_width,
        num_channels), dtype float32, pixel values rescaled to [0, 1] —
        the normalization the official pretrained MoViNet checkpoints
        expect (no ImageNet mean/std subtraction). Verify this against the
        exact checkpoint's documented preprocessing when it's loaded in
        `training/model.py`; adjust `_normalize_frame` in one place if it
        differs.
        """
        if not 0 <= index < len(self):
            raise IndexError(f"index {index} out of range for dataset of size {len(self)}")

        row = self._sequence_df.iloc[index]
        frame_paths = self._resolve_sequence_frame_paths(row.video_id, row.frame_indices)
        clip_tensor = self._load_and_preprocess_clip(frame_paths, sequence_id=row.sequence_id)
        label_index = self.label_to_index[row.class_label]
        return clip_tensor, label_index

    def _resolve_sequence_frame_paths(self, video_id: str, frame_indices: str) -> list[str]:
        paths: list[str] = []
        for token in str(frame_indices).split("|"):
            key = (video_id, int(token))
            if key not in self._frame_lookup:
                raise KeyError(f"Frame not found in frame_manifest: video_id={video_id}, frame_index={token}")
            paths.append(self._frame_lookup[key])
        return paths

    def _load_and_preprocess_clip(self, frame_paths: list[str], sequence_id: str) -> np.ndarray:
        frames = []
        for frame_path in frame_paths:
            try:
                frames.append(self._load_and_preprocess_frame(frame_path))
            except (OSError, UnidentifiedImageError) as exc:
                raise RuntimeError(f"Failed to load frame '{frame_path}' for sequence '{sequence_id}'") from exc

        clip = np.stack(frames, axis=0)
        expected_shape = (len(frame_paths), self.frame_height, self.frame_width, self.num_channels)
        if clip.shape != expected_shape:
            raise RuntimeError(
                f"Sequence '{sequence_id}' produced clip shape {clip.shape}, expected {expected_shape}"
            )
        return clip

    def _load_and_preprocess_frame(self, frame_path: str) -> np.ndarray:
        """Decodes, resizes, and normalizes a single frame image."""
        with Image.open(frame_path) as img:
            img = img.convert("RGB").resize((self.frame_width, self.frame_height), Image.BILINEAR)
            frame = np.asarray(img, dtype=np.float32)
        return self._normalize_frame(frame)

    @staticmethod
    def _normalize_frame(frame: np.ndarray) -> np.ndarray:
        """Rescales uint8-range pixels to [0, 1] float32 — official MoViNet preprocessing."""
        return frame / 255.0

    def __repr__(self) -> str:
        return (
            f"SequenceDataset(split={self.split!r}, num_sequences={len(self)}, "
            f"num_classes={self.num_classes}, "
            f"clip_shape=(T, {self.frame_height}, {self.frame_width}, {self.num_channels}))"
        )
