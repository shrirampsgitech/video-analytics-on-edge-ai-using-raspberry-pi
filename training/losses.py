"""Loss configuration for RetailEdge MoViNet-A0 training.

Defines `LossManager`, which builds the training loss and (optionally)
computes per-class weights from the training data. Model compilation,
metrics, and callbacks are out of scope here -- `train.py` wires
`get_loss()` / `get_class_weights()` into `model.compile(...)` /
`model.fit(class_weight=...)`.

Two things here were verified empirically against the real installed
TensorFlow/Keras, not assumed from memory or documentation:

- `from_logits=True`: `MovinetClassifier`'s output has been confirmed to be
  raw logits, not softmax probabilities (sample outputs contain negative
  values, rows don't sum to 1, and the classifier head's own config reports
  `output_activation: None`) -- see `model.py`'s smoke test for the same check.
- `tf.keras.losses.SparseCategoricalCrossentropy` in the installed Keras
  version does **not** accept a `label_smoothing` argument (confirmed via
  `inspect.signature` and a `TypeError` on construction) -- only
  `CategoricalCrossentropy`/`BinaryCrossentropy` do, since smoothing is
  defined over a dense/one-hot target distribution, not a sparse integer
  label. Rather than switch the whole pipeline to one-hot labels (which
  would break the sparse-integer-label contract `SequenceDataset` and
  `data_pipeline.py` are already built and approved around), this module
  defines `SparseCategoricalCrossentropyWithSmoothing` below: it accepts
  the same sparse integer labels, one-hot encodes internally, and applies
  smoothing there. At `label_smoothing=0` it is mathematically identical to
  plain sparse categorical crossentropy -- verified in the smoke test by
  comparing against Keras's own functional `sparse_categorical_crossentropy`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import tensorflow as tf

from training.config import TrainingConfig
from training.model import MoViNetModelBuilder

logger = logging.getLogger(__name__)


class SparseCategoricalCrossentropyWithSmoothing(tf.keras.losses.Loss):
    """Sparse-label cross-entropy loss that also supports label smoothing.

    Keras's built-in `SparseCategoricalCrossentropy` has no
    `label_smoothing` parameter (confirmed empirically -- see module
    docstring). This class keeps the sparse integer label contract
    (`y_true` shape `(batch,)`, plain class indices) while implementing
    smoothing itself: one-hot encode, blend with a uniform distribution by
    `label_smoothing`, then compute cross-entropy against `y_pred`.

    At `label_smoothing=0.0` this is mathematically identical to
    `tf.keras.losses.sparse_categorical_crossentropy(y_true, y_pred, from_logits=...)`.
    """

    def __init__(
        self,
        num_classes: int,
        label_smoothing: float = 0.0,
        from_logits: bool = True,
        name: str = "sparse_categorical_crossentropy_with_smoothing",
    ) -> None:
        """
        Args:
            num_classes: Number of classes -- needed to one-hot encode the
                sparse integer labels internally.
            label_smoothing: Amount of smoothing in `[0, 1)`. `0.0` disables
                smoothing (equivalent to plain sparse categorical crossentropy).
            from_logits: Whether `y_pred` is raw logits (True) or already
                softmax-normalized probabilities (False).
            name: Keras loss name, for logging/serialization.

        Raises:
            ValueError: `num_classes <= 1` or `label_smoothing` outside `[0, 1)`.
        """
        super().__init__(name=name)
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")

        self.num_classes = num_classes
        self.label_smoothing = label_smoothing
        self.from_logits = from_logits

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        one_hot_labels = tf.one_hot(y_true, depth=self.num_classes, dtype=y_pred.dtype)

        if self.label_smoothing > 0:
            one_hot_labels = one_hot_labels * (1.0 - self.label_smoothing) + self.label_smoothing / self.num_classes

        if self.from_logits:
            return tf.nn.softmax_cross_entropy_with_logits(labels=one_hot_labels, logits=y_pred)

        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon())
        return -tf.reduce_sum(one_hot_labels * tf.math.log(y_pred), axis=-1)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update(
            {
                "num_classes": self.num_classes,
                "label_smoothing": self.label_smoothing,
                "from_logits": self.from_logits,
            }
        )
        return config


class LossManager:
    """Builds the training loss and, optionally, per-class weights.

    Class weights (when `config.use_class_weights` is True) are computed
    once at construction time from the **train** split's sequence manifest
    -- never val/test, for the same reason `SequenceDataset` only ever
    creates `labels.json` from train: it's the only split guaranteed to
    contain every class. Reading is done directly from
    `train_sequences.csv` + `labels.json` (plain CSV/JSON, both already
    produced by earlier pipeline stages), not through `SequenceDataset`,
    since going through `SequenceDataset.__getitem__` would decode and
    resize every frame of every training sequence just to count labels --
    measured at roughly 0.18s/sequence elsewhere in this project, that's
    minutes of wasted image I/O for something that should be instant.

    Typical usage::

        loss_manager = LossManager(config)
        model.compile(
            optimizer=...,
            loss=loss_manager.get_loss(),
        )
        model.fit(..., class_weight=loss_manager.get_class_weights())
    """

    def __init__(self, config: TrainingConfig) -> None:
        """
        Args:
            config: The run's TrainingConfig. Supplies `label_smoothing`,
                `use_class_weights`, `labels_path` (for `num_classes`), and
                (if `use_class_weights` is True) `train_sequences_path`.

        Raises:
            FileNotFoundError: `labels.json` doesn't exist yet, or
                (when `use_class_weights` is True) `train_sequences_path` doesn't.
            ValueError: A class in the train manifest has zero samples
                (would require dividing by zero) or isn't present in
                `labels.json`.
        """
        self.config = config
        self.num_classes = MoViNetModelBuilder.num_classes_from_labels_file(config.labels_path)
        self._class_weights: Optional[dict[int, float]] = None

        if config.use_class_weights:
            self._class_weights = self._compute_class_weights_from_manifest(
                config.train_sequences_path, config.labels_path
            )

    def get_loss(self) -> tf.keras.losses.Loss:
        """Builds the configured loss.

        Returns:
            A `SparseCategoricalCrossentropyWithSmoothing` configured with
            `from_logits=True` (see module docstring),
            `label_smoothing=config.label_smoothing`, and
            `num_classes` derived from `labels.json`.
        """
        return SparseCategoricalCrossentropyWithSmoothing(
            num_classes=self.num_classes,
            label_smoothing=self.config.label_smoothing,
            from_logits=True,
        )

    def get_class_weights(self) -> Optional[dict[int, float]]:
        """Returns the `{class_index: weight}` dict for `model.fit(class_weight=...)`.

        Returns:
            The precomputed weight dict if `config.use_class_weights` is
            True, otherwise None (pass straight through to
            `model.fit(class_weight=...)` -- None means "no weighting").
        """
        return self._class_weights

    # ------------------------------------------------------------------
    # Class weight computation
    # ------------------------------------------------------------------
    @staticmethod
    def compute_class_weights(label_indices: Sequence[int], num_classes: int) -> dict[int, float]:
        """Computes balanced class weights from a list of integer label indices.

        Uses the standard "balanced" formula (the same one
        `sklearn.utils.class_weight.compute_class_weight('balanced', ...)`
        implements): `weight_c = n_samples / (num_classes * count_c)`. A
        class with average frequency gets weight ~1.0; rarer classes get
        weight > 1.0; the majority class gets weight < 1.0.

        Args:
            label_indices: One integer class index per training example
                (e.g. the `class_label` column of `train_sequences.csv`,
                mapped through `labels.json`).
            num_classes: Total number of classes (the weight dict always
                has exactly this many entries).

        Returns:
            `{class_index: weight}` for every class index in
            `range(num_classes)`.

        Raises:
            ValueError: `num_classes <= 0`, `label_indices` is empty, an
                index falls outside `[0, num_classes)`, or some class has
                zero samples (a balanced weight would require dividing by
                zero -- this class needs data, not a computed weight).
        """
        if num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}")
        if len(label_indices) == 0:
            raise ValueError("label_indices must not be empty")

        counts = np.zeros(num_classes, dtype=np.int64)
        for label in label_indices:
            if not (0 <= label < num_classes):
                raise ValueError(f"label index {label} out of range for num_classes={num_classes}")
            counts[label] += 1

        empty_classes = [class_index for class_index, count in enumerate(counts) if count == 0]
        if empty_classes:
            raise ValueError(
                f"Class index(es) {empty_classes} have zero samples in label_indices -- "
                f"a balanced weight can't be computed for a class with no data."
            )

        total_samples = len(label_indices)
        weights = total_samples / (num_classes * counts)
        return {class_index: float(weight) for class_index, weight in enumerate(weights)}

    @staticmethod
    def _compute_class_weights_from_manifest(sequences_csv_path: Path, labels_path: Path) -> dict[int, float]:
        """Reads class_label counts straight from a sequence manifest CSV + labels.json (no image I/O)."""
        if not sequences_csv_path.is_file():
            raise FileNotFoundError(f"Sequence manifest not found: {sequences_csv_path}")
        if not labels_path.is_file():
            raise FileNotFoundError(f"labels.json not found: {labels_path}")

        label_to_index = {
            str(label): int(index) for label, index in json.loads(labels_path.read_text(encoding="utf-8")).items()
        }
        class_labels = pd.read_csv(sequences_csv_path)["class_label"]

        unknown_classes = set(class_labels.unique()) - set(label_to_index)
        if unknown_classes:
            raise ValueError(
                f"Class(es) {sorted(unknown_classes)} in {sequences_csv_path} have no entry in {labels_path}"
            )

        label_indices = class_labels.map(label_to_index).tolist()
        weights = LossManager.compute_class_weights(label_indices, num_classes=len(label_to_index))

        logger.info(
            "Computed class weights from %s (%d samples, %d classes): %s",
            sequences_csv_path,
            len(label_indices),
            len(label_to_index),
            {k: round(v, 3) for k, v in weights.items()},
        )
        return weights


if __name__ == "__main__":
    # Smoke test: (1) loss object creation, (2) class-weight computation on a
    # synthetic imbalanced distribution with hand-checkable expected values,
    # (3) label smoothing configuration (including a numerical equivalence
    # check against Keras's own functional API at smoothing=0), plus (4) an
    # integration check against the real project manifest/labels.json.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # --- 1. Loss object creation ---
    no_weight_config = TrainingConfig.for_local(run_id="losses_smoke_test", use_class_weights=False)
    manager = LossManager(no_weight_config)
    loss = manager.get_loss()
    assert isinstance(loss, tf.keras.losses.Loss)
    loss_config = loss.get_config()
    assert loss_config["from_logits"] is True, "loss must be configured with from_logits=True"
    assert loss_config["num_classes"] == manager.num_classes
    logger.info(
        "[1/4] Loss object created: %s (from_logits=True, num_classes=%d) -- OK",
        type(loss).__name__,
        loss_config["num_classes"],
    )

    # use_class_weights=False -> no manifest needed, get_class_weights() is None
    assert manager.get_class_weights() is None
    logger.info("[1/4] get_class_weights() is None when use_class_weights=False -- OK")

    # --- 2. Class-weight computation on a synthetic imbalanced distribution ---
    # 3 classes: class 0 x6, class 1 x3, class 2 x1 (10 samples total).
    # balanced weight_c = 10 / (3 * count_c)
    synthetic_labels = [0] * 6 + [1] * 3 + [2] * 1
    weights = LossManager.compute_class_weights(synthetic_labels, num_classes=3)
    expected = {0: 10 / (3 * 6), 1: 10 / (3 * 3), 2: 10 / (3 * 1)}
    for class_index, expected_weight in expected.items():
        assert abs(weights[class_index] - expected_weight) < 1e-9, (
            f"class {class_index}: expected {expected_weight}, got {weights[class_index]}"
        )
    assert weights[2] > weights[1] > weights[0], "rarer classes must get strictly larger weights"
    logger.info("[2/4] Synthetic imbalanced-distribution weights: %s -- OK (matches hand-computed values)", weights)

    # zero-sample class must raise, not silently divide by zero
    try:
        LossManager.compute_class_weights([0, 0, 1], num_classes=3)  # class 2 has 0 samples
        raise AssertionError("expected ValueError for a class with zero samples")
    except ValueError as exc:
        logger.info("[2/4] Zero-sample class correctly raises: %s -- OK", exc)

    # --- 3. Label smoothing configuration ---
    smoothed_config = TrainingConfig.for_local(
        run_id="losses_smoke_test", use_class_weights=False, label_smoothing=0.2
    )
    smoothed_loss = LossManager(smoothed_config).get_loss()
    assert smoothed_loss.get_config()["label_smoothing"] == 0.2
    logger.info("[3/4] label_smoothing=0.2 correctly configured on the loss object -- OK")

    default_smoothed_loss = manager.get_loss()
    assert default_smoothed_loss.get_config()["label_smoothing"] == no_weight_config.label_smoothing
    logger.info("[3/4] default label_smoothing=%s correctly configured -- OK", no_weight_config.label_smoothing)

    # Numerical check: at label_smoothing=0, our custom loss must match
    # Keras's own functional sparse_categorical_crossentropy exactly.
    rng = np.random.default_rng(0)
    batch_logits = tf.convert_to_tensor(rng.normal(size=(5, manager.num_classes)).astype("float32"))
    batch_labels = tf.convert_to_tensor(rng.integers(0, manager.num_classes, size=(5,)).astype("int32"))

    zero_smoothing_loss = SparseCategoricalCrossentropyWithSmoothing(
        num_classes=manager.num_classes, label_smoothing=0.0, from_logits=True
    )
    ours = zero_smoothing_loss.call(batch_labels, batch_logits).numpy()
    keras_reference = tf.keras.losses.sparse_categorical_crossentropy(
        batch_labels, batch_logits, from_logits=True
    ).numpy()
    assert np.allclose(ours, keras_reference, atol=1e-5), (
        f"at label_smoothing=0, custom loss must equal Keras's own sparse CE: ours={ours}, keras={keras_reference}"
    )
    logger.info(
        "[3/4] label_smoothing=0 numerically matches Keras's built-in sparse_categorical_crossentropy -- OK "
        "(max diff %.2e)",
        float(np.max(np.abs(ours - keras_reference))),
    )

    # --- 4. Integration check: automatic computation from the real project manifest ---
    real_config = TrainingConfig.for_local(run_id="losses_smoke_test", use_class_weights=True)
    real_manager = LossManager(real_config)
    real_weights = real_manager.get_class_weights()
    assert real_weights is not None

    with real_config.labels_path.open(encoding="utf-8") as f:
        label_to_index = json.load(f)
    assert len(real_weights) == len(label_to_index), "one weight per class in labels.json"
    logger.info(
        "[4/4] Real project class weights (index -> weight): %s", {k: round(v, 3) for k, v in real_weights.items()}
    )
    normal_videos_index = label_to_index["NormalVideos"]
    robbery_index = label_to_index["Robbery"]
    assert real_weights[normal_videos_index] < 1.0, "NormalVideos is the majority class -- weight should be < 1.0"
    assert real_weights[robbery_index] > 1.0, "Robbery is a scarce class -- weight should be > 1.0"
    assert real_weights[robbery_index] > real_weights[normal_videos_index]
    logger.info(
        "[4/4] NormalVideos weight=%.3f (majority, <1.0) < Robbery weight=%.3f (scarce, >1.0) -- OK",
        real_weights[normal_videos_index],
        real_weights[robbery_index],
    )

    logger.info("LossManager smoke test passed.")
