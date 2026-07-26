"""Central configuration for the RetailEdge MoViNet-A0 training pipeline.

Single source of truth for every path and hyperparameter used by the
training stage. Nothing in `training/` should hardcode a path or
hyperparameter that belongs here — modules take a `TrainingConfig` instance
and read from it, so a run is fully reproducible from one object.

Design decisions this file encodes (see project design record for the
full rationale, not repeated here):
    - Phase A (head warmup) uses a higher LR than Phase B (fine-tuning);
      `__post_init__` enforces phase_b_learning_rate < phase_a_learning_rate
      so the two phases can't accidentally be inverted.
    - `sequence_length` defaults to and is cross-checked against the value
      already baked into the sequence-generation stage
      (`preprocessing.sequence_config.DEFAULT_SEQUENCE_LENGTH`), rather than
      being re-guessed here, since training on a sequence length the
      manifests weren't built for would silently corrupt every batch.
    - `num_classes` is deliberately NOT a config field: the class set is a
      property of the training data (after `excluded_classes` are dropped),
      discovered from `labels.json` when the dataset/model are built, not a
      number to hardcode and let drift out of sync with the data.
    - `labels_path` is one canonical file shared across all runs (not
      per-run) — the class_label <-> index mapping must stay identical
      across every checkpoint and at inference time; a per-run mapping
      would silently break compatibility between runs.
    - `project_root` and `input_root` are deliberately two separate fields,
      not one: on Kaggle, dataset inputs (sequence manifests, frame
      manifest) are mounted read-only under `/kaggle/input/<slug>`, while
      outputs (checkpoints/logs/exports/labels.json) must go under the
      separate, writable `/kaggle/working`. A single root can't serve both.
      `input_root` defaults to None, which falls back to `project_root` --
      exactly local dev's original single-root behavior, unchanged.
    - `raw_dataset_root` exists because `frame_manifest.csv` stores frame
      paths *relative* to wherever the raw images live (see
      preprocessing/manifest.py), never absolute -- a manifest generated on
      one machine is otherwise meaningless on any other (Kaggle, Docker, a
      Raspberry Pi, a different developer's machine). This field is what
      lets each environment supply its own root without touching the
      manifest or any pipeline code.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from preprocessing.sequence_config import DEFAULT_EXCLUDED_CLASSES, DEFAULT_SEQUENCE_LENGTH

logger = logging.getLogger(__name__)

_ALLOWED_EARLY_STOPPING_METRICS = frozenset({"val_macro_f1", "val_loss", "val_accuracy"})


def _default_run_id() -> str:
    """Timestamp-based run id, unique enough for sequential local/Kaggle runs."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _is_kaggle_environment() -> bool:
    """Best-effort detection of a Kaggle Notebook runtime."""
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ or Path("/kaggle/input").exists()


@dataclass(frozen=True)
class TrainingConfig:
    # ------------------------------------------------------------------
    # Environment / run identity
    # ------------------------------------------------------------------
    project_root: Path = Path(".")
    # Where read-only dataset inputs (sequence manifests, frame manifest)
    # are resolved from, when given as relative paths. None (the default)
    # falls back to project_root -- exactly local dev's original single-root
    # behavior, unchanged. Set this on Kaggle, where inputs are mounted
    # read-only under /kaggle/input/<dataset-slug> while project_root
    # (/kaggle/working) is the separate, writable output root -- a single
    # root can't serve both, since /kaggle/input can't be written to and
    # /kaggle/working starts empty. kinetics_checkpoint_path is unaffected
    # by this field; pass it as an absolute path directly (see for_kaggle()).
    input_root: Optional[Path] = None
    run_id: str = field(default_factory=_default_run_id)

    # ------------------------------------------------------------------
    # Dataset input paths (relative to input_root, falling back to
    # project_root if input_root is unset; absolute paths pass through
    # unchanged either way)
    # ------------------------------------------------------------------
    sequences_dir: Path = Path("data/processed/sequences")
    frame_manifest_relative_path: Path = Path("data/processed/frame_manifest.csv")
    # Where the raw extracted-frame images (dataset/<class>/<file>.png) live.
    # frame_manifest.csv's frame_path column stores paths *relative to this
    # root* (e.g. "Burglary/Burglary005_x264_0.png") -- see
    # preprocessing/manifest.py -- so this root is what turns a manifest row
    # back into an openable file. Defaults to "dataset" (matching local dev's
    # existing layout, resolved like any other input path); on Kaggle, pass
    # an absolute path to wherever the raw-images dataset is mounted, e.g.
    # Path("/kaggle/input/retailedge-ucfcrime-images").
    raw_dataset_root: Path = Path("dataset")

    # ------------------------------------------------------------------
    # Output root (checkpoints / logs / exports / labels all live under this)
    # ------------------------------------------------------------------
    models_dir: Path = Path("models")

    # ------------------------------------------------------------------
    # Dataset / sequence parameters — must match the sequence-generation stage
    # ------------------------------------------------------------------
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH
    excluded_classes: frozenset[str] = field(default_factory=lambda: DEFAULT_EXCLUDED_CLASSES)

    # ------------------------------------------------------------------
    # Model input shape (MoViNet-A0 default; verify against the exact
    # pretrained checkpoint before finalizing — see model.py)
    # ------------------------------------------------------------------
    frame_height: int = 172
    frame_width: int = 172
    num_channels: int = 3

    # ------------------------------------------------------------------
    # Pretrained weights
    # ------------------------------------------------------------------
    # Not validated for existence here: on Kaggle this is typically supplied
    # as an attached input dataset that may not be mounted yet at config
    # construction time. Existence is checked when model.py actually loads it.
    kinetics_checkpoint_path: Optional[Path] = None

    # ------------------------------------------------------------------
    # Data pipeline
    # ------------------------------------------------------------------
    batch_size: int = 4
    shuffle_buffer_size: int = 512
    random_seed: int = 42

    # ------------------------------------------------------------------
    # Phase A — classifier head warmup (backbone frozen)
    # ------------------------------------------------------------------
    phase_a_epochs: int = 8
    phase_a_learning_rate: float = 1e-3

    # ------------------------------------------------------------------
    # Phase B — fine-tuning (top backbone blocks unfrozen)
    # ------------------------------------------------------------------
    phase_b_max_epochs: int = 60
    phase_b_learning_rate: float = 1e-4
    phase_b_unfrozen_blocks: int = 3

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------
    use_class_weights: bool = True
    label_smoothing: float = 0.1

    # ------------------------------------------------------------------
    # Optimizer (AdamW)
    # ------------------------------------------------------------------
    weight_decay: float = 1e-4

    # ------------------------------------------------------------------
    # LR schedule (ReduceLROnPlateau)
    # ------------------------------------------------------------------
    lr_reduce_factor: float = 0.5
    lr_reduce_patience: int = 4
    lr_min: float = 1e-6

    # ------------------------------------------------------------------
    # Early stopping (Phase B only)
    # ------------------------------------------------------------------
    early_stopping_metric: str = "val_macro_f1"
    early_stopping_patience: int = 10

    def __post_init__(self) -> None:
        self._validate()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _validate(self) -> None:
        if self.sequence_length <= 0:
            raise ValueError(f"sequence_length must be positive, got {self.sequence_length}")
        if self.sequence_length != DEFAULT_SEQUENCE_LENGTH:
            logger.warning(
                "sequence_length=%d does not match the sequence-generation stage's "
                "DEFAULT_SEQUENCE_LENGTH=%d. Only proceed if the sequence manifests "
                "were regenerated with this new length.",
                self.sequence_length,
                DEFAULT_SEQUENCE_LENGTH,
            )

        for name, value in (
            ("frame_height", self.frame_height),
            ("frame_width", self.frame_width),
            ("num_channels", self.num_channels),
            ("batch_size", self.batch_size),
            ("shuffle_buffer_size", self.shuffle_buffer_size),
            ("phase_a_epochs", self.phase_a_epochs),
            ("phase_b_max_epochs", self.phase_b_max_epochs),
            ("lr_reduce_patience", self.lr_reduce_patience),
            ("early_stopping_patience", self.early_stopping_patience),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        for name, value in (
            ("phase_a_learning_rate", self.phase_a_learning_rate),
            ("phase_b_learning_rate", self.phase_b_learning_rate),
            ("lr_min", self.lr_min),
        ):
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")

        if self.phase_b_unfrozen_blocks < 0:
            raise ValueError(
                f"phase_b_unfrozen_blocks must be >= 0, got {self.phase_b_unfrozen_blocks}"
            )

        if self.weight_decay < 0:
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay}")

        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {self.label_smoothing}")

        if not (0.0 < self.lr_reduce_factor < 1.0):
            raise ValueError(f"lr_reduce_factor must be in (0, 1), got {self.lr_reduce_factor}")

        # Protects the Phase A -> Phase B design invariant: fine-tuning must
        # move the pretrained backbone more gently than the initial head
        # warmup, or the backbone risks catastrophic forgetting the moment
        # it's unfrozen.
        if self.phase_b_learning_rate >= self.phase_a_learning_rate:
            raise ValueError(
                "phase_b_learning_rate must be lower than phase_a_learning_rate "
                f"(got phase_a={self.phase_a_learning_rate}, phase_b={self.phase_b_learning_rate})"
            )

        if self.early_stopping_metric not in _ALLOWED_EARLY_STOPPING_METRICS:
            raise ValueError(
                f"early_stopping_metric must be one of {sorted(_ALLOWED_EARLY_STOPPING_METRICS)}, "
                f"got '{self.early_stopping_metric}'"
            )

        if not self.run_id.strip():
            raise ValueError("run_id must not be empty")

    # ------------------------------------------------------------------
    # Path resolution helpers
    # ------------------------------------------------------------------
    def _resolve(self, relative_or_absolute: Path) -> Path:
        """Join a path onto project_root (the writable output root) unless it's already absolute."""
        return relative_or_absolute if relative_or_absolute.is_absolute() else self.project_root / relative_or_absolute

    def _resolve_input(self, relative_or_absolute: Path) -> Path:
        """Join a path onto input_root (the read-only dataset root) unless it's already absolute.

        Falls back to project_root when input_root is unset -- exactly
        local dev's original (single-root) behavior, unchanged. See
        input_root's field docstring for why dataset-input paths and
        output paths need to be resolvable against different roots on Kaggle.
        """
        if relative_or_absolute.is_absolute():
            return relative_or_absolute
        root = self.input_root if self.input_root is not None else self.project_root
        return root / relative_or_absolute

    @property
    def frame_manifest_path(self) -> Path:
        return self._resolve_input(self.frame_manifest_relative_path)

    @property
    def raw_dataset_root_path(self) -> Path:
        """Resolved root that frame_manifest.csv's relative frame_path values are joined onto."""
        return self._resolve_input(self.raw_dataset_root)

    @property
    def train_sequences_path(self) -> Path:
        return self._resolve_input(self.sequences_dir) / "train_sequences.csv"

    @property
    def val_sequences_path(self) -> Path:
        return self._resolve_input(self.sequences_dir) / "val_sequences.csv"

    @property
    def test_sequences_path(self) -> Path:
        return self._resolve_input(self.sequences_dir) / "test_sequences.csv"

    @property
    def labels_path(self) -> Path:
        """Canonical, run-independent class_label <-> index mapping."""
        return self._resolve(self.models_dir) / "labels.json"

    @property
    def checkpoint_dir(self) -> Path:
        return self._resolve(self.models_dir) / "checkpoints" / self.run_id

    @property
    def log_dir(self) -> Path:
        return self._resolve(self.models_dir) / "logs" / self.run_id

    @property
    def export_dir(self) -> Path:
        return self._resolve(self.models_dir) / "exports" / self.run_id

    @property
    def run_config_path(self) -> Path:
        """Where this exact config is persisted for reproducibility (see train.py's run_training())."""
        return self.checkpoint_dir / "run_config.json"

    @property
    def input_shape(self) -> tuple[int, int, int, int]:
        """(sequence_length, height, width, channels) — one training example's tensor shape."""
        return (self.sequence_length, self.frame_height, self.frame_width, self.num_channels)

    # ------------------------------------------------------------------
    # Environment-specific factories
    # ------------------------------------------------------------------
    @classmethod
    def for_local(cls, **overrides: object) -> "TrainingConfig":
        """Config rooted at the current working directory (local dev in VS Code)."""
        defaults: dict[str, object] = {"project_root": Path(".")}
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def for_kaggle(cls, input_root: Optional[Path] = None, **overrides: object) -> "TrainingConfig":
        """Config rooted at /kaggle/working for outputs (checkpoints/logs/exports/labels.json).

        Args:
            input_root: Where read-only dataset inputs (sequence manifests,
                frame manifest) are mounted -- typically
                `/kaggle/input/<dataset-slug>`. Defaults to None, which
                resolves those paths under project_root (/kaggle/working)
                instead -- i.e. the behavior before this parameter existed.
                Pass it explicitly to match Kaggle's actual mount layout::

                    TrainingConfig.for_kaggle(
                        input_root=Path("/kaggle/input/retailedge-project"),
                        raw_dataset_root=Path("/kaggle/input/retailedge-ucfcrime-images"),
                        kinetics_checkpoint_path=Path(
                            "/kaggle/input/movinet-a0-base/movinet_a0_base"
                        ),
                    )

                `kinetics_checkpoint_path` and `raw_dataset_root` are each
                unaffected by `input_root` when given as absolute paths --
                they typically live in their own, separately-named input
                datasets -- so pass them as absolute paths directly, as above.
            **overrides: Any other TrainingConfig field to override.
        """
        defaults: dict[str, object] = {"project_root": Path("/kaggle/working"), "input_root": input_root}
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def auto(cls, **overrides: object) -> "TrainingConfig":
        """Detects Kaggle vs local and builds the matching config."""
        factory = cls.for_kaggle if _is_kaggle_environment() else cls.for_local
        return factory(**overrides)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-serializable view of every field, for persisting to run_config.json."""
        return {
            "project_root": str(self.project_root),
            "input_root": str(self.input_root) if self.input_root is not None else None,
            "run_id": self.run_id,
            "sequences_dir": str(self.sequences_dir),
            "frame_manifest_relative_path": str(self.frame_manifest_relative_path),
            "raw_dataset_root": str(self.raw_dataset_root),
            "models_dir": str(self.models_dir),
            "sequence_length": self.sequence_length,
            "excluded_classes": sorted(self.excluded_classes),
            "frame_height": self.frame_height,
            "frame_width": self.frame_width,
            "num_channels": self.num_channels,
            "kinetics_checkpoint_path": str(self.kinetics_checkpoint_path)
            if self.kinetics_checkpoint_path
            else None,
            "batch_size": self.batch_size,
            "shuffle_buffer_size": self.shuffle_buffer_size,
            "random_seed": self.random_seed,
            "phase_a_epochs": self.phase_a_epochs,
            "phase_a_learning_rate": self.phase_a_learning_rate,
            "phase_b_max_epochs": self.phase_b_max_epochs,
            "phase_b_learning_rate": self.phase_b_learning_rate,
            "phase_b_unfrozen_blocks": self.phase_b_unfrozen_blocks,
            "use_class_weights": self.use_class_weights,
            "label_smoothing": self.label_smoothing,
            "weight_decay": self.weight_decay,
            "lr_reduce_factor": self.lr_reduce_factor,
            "lr_reduce_patience": self.lr_reduce_patience,
            "lr_min": self.lr_min,
            "early_stopping_metric": self.early_stopping_metric,
            "early_stopping_patience": self.early_stopping_patience,
        }
