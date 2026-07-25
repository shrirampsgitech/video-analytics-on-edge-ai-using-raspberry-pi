"""Keras callback configuration for RetailEdge MoViNet-A0 training.

Defines `CallbackManager`, which builds the standard callback set --
checkpointing (best + last), early stopping, LR reduction on plateau, CSV
history logging, and (optionally) TensorBoard -- purely from
`TrainingConfig`. This module does not compile the model, track
metrics/losses itself, implement transfer learning, or run any training
loop; `train.py` calls `get_callbacks()` and passes the result to
`model.fit(callbacks=...)`.

Monitor metric: `TrainingConfig` exposes exactly one configurable metric
name, `early_stopping_metric` (validated at config-construction time to be
one of `"val_macro_f1"`, `"val_accuracy"`, `"val_loss"`). Since hardcoding a
*different* metric name for ModelCheckpoint or ReduceLROnPlateau would
violate "don't hardcode monitor names", all three watch that same
configured metric -- not a stylistic choice, the only option consistent
with both constraints given the config's actual fields. `mode` ("max" vs
"min") is derived from which of those three metric names is configured,
not hardcoded either.

Callbacks are built via `tf_keras.callbacks.*`, not `tf.keras.callbacks.*`
(Keras 3 in this TensorFlow version). Confirmed empirically, discovered
while integrating this module with `train.py`: `tf_keras`'s `Model.fit()`
checks every callback for a `_implements_train_batch_hooks` attribute that
only `tf_keras`'s own `Callback` base class defines -- a `tf.keras`-based
callback (Keras 3) lacks it entirely and raises `AttributeError` the moment
`fit()` is called, regardless of which specific callback type. Since
MoViNet's `MovinetClassifier` is a `tf_keras.Model`, every callback handed
to it must be `tf_keras`-based too. This is the same `tf.keras`-vs-`tf_keras`
class-hierarchy split already found in `transfer_learning.py`, here
affecting callback base classes instead of layer `isinstance` checks.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import tf_keras

from training.config import TrainingConfig

logger = logging.getLogger(__name__)

# Mirrors TrainingConfig._ALLOWED_EARLY_STOPPING_METRICS exactly -- every
# metric name TrainingConfig's own validation permits has a known direction
# here, so this lookup can never miss for a validly-constructed config.
_MODE_BY_METRIC = {
    "val_macro_f1": "max",
    "val_accuracy": "max",
    "val_loss": "min",
}


class CallbackManager:
    """Builds the standard Keras callback set for a training run, entirely from TrainingConfig.

    Typical usage::

        callback_manager = CallbackManager(config)
        model.fit(..., callbacks=callback_manager.get_callbacks())
    """

    def __init__(self, config: TrainingConfig) -> None:
        """
        Args:
            config: The run's TrainingConfig. Supplies `checkpoint_dir`,
                `log_dir`, `early_stopping_metric`, `early_stopping_patience`,
                `lr_reduce_factor`, `lr_reduce_patience`, and `lr_min`.
                `checkpoint_dir`/`log_dir`/the TensorBoard subdirectory are
                created immediately if they don't already exist.
        """
        self.config = config
        self._mode = _MODE_BY_METRIC[config.early_stopping_metric]
        self._ensure_directories()

    def _ensure_directories(self) -> None:
        """Creates every directory a callback in this module writes to, if missing."""
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.config.log_dir.mkdir(parents=True, exist_ok=True)
        self.tensorboard_log_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Output paths (all derived from TrainingConfig, none hardcoded)
    # ------------------------------------------------------------------
    @property
    def best_checkpoint_path(self) -> Path:
        """Where the best-so-far weights (by `config.early_stopping_metric`) are saved."""
        return self.config.checkpoint_dir / "best.weights.h5"

    @property
    def last_checkpoint_path(self) -> Path:
        """Where the most recent epoch's weights are saved, for resuming an interrupted run."""
        return self.config.checkpoint_dir / "last.weights.h5"

    @property
    def csv_log_path(self) -> Path:
        """Where the per-epoch training history CSV is written."""
        return self.config.log_dir / "training_history.csv"

    @property
    def tensorboard_log_dir(self) -> Path:
        """Where TensorBoard event files are written."""
        return self.config.log_dir / "tensorboard"

    # ------------------------------------------------------------------
    # Individual callback builders
    # ------------------------------------------------------------------
    def create_best_checkpoint_callback(self) -> tf_keras.callbacks.ModelCheckpoint:
        """ModelCheckpoint that saves weights only when `config.early_stopping_metric` improves."""
        return tf_keras.callbacks.ModelCheckpoint(
            filepath=str(self.best_checkpoint_path),
            monitor=self.config.early_stopping_metric,
            mode=self._mode,
            save_best_only=True,
            save_weights_only=True,
            verbose=1,
        )

    def create_last_checkpoint_callback(self) -> tf_keras.callbacks.ModelCheckpoint:
        """ModelCheckpoint that saves weights every epoch, regardless of performance (for resuming)."""
        return tf_keras.callbacks.ModelCheckpoint(
            filepath=str(self.last_checkpoint_path),
            save_best_only=False,
            save_weights_only=True,
            verbose=0,
        )

    def create_early_stopping_callback(self) -> tf_keras.callbacks.EarlyStopping:
        """EarlyStopping on `config.early_stopping_metric`, with `config.early_stopping_patience`."""
        return tf_keras.callbacks.EarlyStopping(
            monitor=self.config.early_stopping_metric,
            mode=self._mode,
            patience=self.config.early_stopping_patience,
            restore_best_weights=True,
            verbose=1,
        )

    def create_reduce_lr_callback(self) -> tf_keras.callbacks.ReduceLROnPlateau:
        """ReduceLROnPlateau on `config.early_stopping_metric`, per `config.lr_reduce_factor/patience/min`."""
        return tf_keras.callbacks.ReduceLROnPlateau(
            monitor=self.config.early_stopping_metric,
            mode=self._mode,
            factor=self.config.lr_reduce_factor,
            patience=self.config.lr_reduce_patience,
            min_lr=self.config.lr_min,
            verbose=1,
        )

    def create_csv_logger_callback(self) -> tf_keras.callbacks.CSVLogger:
        """CSVLogger appending one row per epoch to `csv_log_path`."""
        return tf_keras.callbacks.CSVLogger(filename=str(self.csv_log_path), append=True)

    def create_tensorboard_callback(self) -> tf_keras.callbacks.TensorBoard:
        """TensorBoard callback writing event files to `tensorboard_log_dir`."""
        return tf_keras.callbacks.TensorBoard(log_dir=str(self.tensorboard_log_dir))

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    def get_callbacks(self, include_tensorboard: bool = True) -> list[tf_keras.callbacks.Callback]:
        """Builds the full callback list, ready for `model.fit(callbacks=...)`.

        Args:
            include_tensorboard: Whether to include the TensorBoard
                callback. Default True; set False to skip it (e.g. if
                TensorBoard isn't being used for a given run) without
                needing a second manager or config.

        Returns:
            `[best_checkpoint, last_checkpoint, early_stopping, reduce_lr,
            csv_logger]`, plus `tensorboard` appended if requested.
        """
        callbacks: list[tf_keras.callbacks.Callback] = [
            self.create_best_checkpoint_callback(),
            self.create_last_checkpoint_callback(),
            self.create_early_stopping_callback(),
            self.create_reduce_lr_callback(),
            self.create_csv_logger_callback(),
        ]
        if include_tensorboard:
            callbacks.append(self.create_tensorboard_callback())

        logger.info(
            "Built %d callback(s) for run '%s', monitoring '%s' (mode=%s)",
            len(callbacks),
            self.config.run_id,
            self.config.early_stopping_metric,
            self._mode,
        )
        return callbacks


if __name__ == "__main__":
    # Smoke test: (1) callback creation, (2) directory creation, (3) correct
    # callback configuration (values traced back to TrainingConfig, not
    # hardcoded), (4) callback list generation.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    smoke_config = TrainingConfig.for_local(
        run_id="callbacks_smoke_test",
        early_stopping_metric="val_macro_f1",
        early_stopping_patience=7,
        lr_reduce_factor=0.3,
        lr_reduce_patience=2,
        lr_min=1e-7,
    )

    # --- 1. Callback creation ---
    manager = CallbackManager(smoke_config)
    best_ckpt = manager.create_best_checkpoint_callback()
    last_ckpt = manager.create_last_checkpoint_callback()
    early_stop = manager.create_early_stopping_callback()
    reduce_lr = manager.create_reduce_lr_callback()
    csv_logger = manager.create_csv_logger_callback()
    tensorboard = manager.create_tensorboard_callback()
    assert isinstance(best_ckpt, tf_keras.callbacks.ModelCheckpoint)
    assert isinstance(last_ckpt, tf_keras.callbacks.ModelCheckpoint)
    assert isinstance(early_stop, tf_keras.callbacks.EarlyStopping)
    assert isinstance(reduce_lr, tf_keras.callbacks.ReduceLROnPlateau)
    assert isinstance(csv_logger, tf_keras.callbacks.CSVLogger)
    assert isinstance(tensorboard, tf_keras.callbacks.TensorBoard)
    logger.info("[1/4] All six callback types created successfully -- OK")

    # --- 2. Directory creation ---
    assert smoke_config.checkpoint_dir.is_dir(), "checkpoint_dir must exist after CallbackManager construction"
    assert smoke_config.log_dir.is_dir(), "log_dir must exist after CallbackManager construction"
    assert manager.tensorboard_log_dir.is_dir(), "tensorboard_log_dir must exist after CallbackManager construction"
    logger.info(
        "[2/4] Directories auto-created: %s, %s, %s -- OK",
        smoke_config.checkpoint_dir,
        smoke_config.log_dir,
        manager.tensorboard_log_dir,
    )

    # --- 3. Correct callback configuration (traced back to TrainingConfig) ---
    # ModelCheckpoint/EarlyStopping don't expose a plain `.mode` attribute in
    # tf_keras (only ReduceLROnPlateau does) -- they convert it internally to
    # `monitor_op` (np.greater for "max", np.less for "min"), confirmed
    # empirically. Checking `monitor_op` (and ModelCheckpoint's `.best` init
    # sentinel: -inf for max, +inf for min) verifies the same thing.
    assert best_ckpt.monitor == "val_macro_f1"
    assert best_ckpt.monitor_op is np.greater, "mode='max' must compare with np.greater"
    assert best_ckpt.best == float("-inf"), "max-mode ModelCheckpoint must start from -inf"
    assert best_ckpt.save_best_only is True
    assert best_ckpt.save_weights_only is True
    assert best_ckpt.filepath == str(manager.best_checkpoint_path)

    assert last_ckpt.save_best_only is False
    assert last_ckpt.filepath == str(manager.last_checkpoint_path)

    assert early_stop.monitor == "val_macro_f1"
    assert early_stop.patience == 7, "must come from config.early_stopping_patience, not a hardcoded value"
    assert early_stop.monitor_op is np.greater, "mode='max' must compare with np.greater"
    assert early_stop.restore_best_weights is True

    assert reduce_lr.monitor == "val_macro_f1"
    assert reduce_lr.mode == "max", "ReduceLROnPlateau does expose .mode directly, unlike the other two"
    assert reduce_lr.factor == 0.3, "must come from config.lr_reduce_factor"
    assert reduce_lr.patience == 2, "must come from config.lr_reduce_patience"
    assert reduce_lr.min_lr == 1e-7, "must come from config.lr_min"

    assert csv_logger.filename == str(manager.csv_log_path)
    assert tensorboard.log_dir == str(manager.tensorboard_log_dir)
    logger.info("[3/4] Every callback's configuration matches TrainingConfig values exactly -- OK")

    # A config with a different monitored metric must flip mode to "min" and
    # propagate that to every callback -- proves mode isn't hardcoded either.
    loss_config = TrainingConfig.for_local(run_id="callbacks_smoke_test_loss", early_stopping_metric="val_loss")
    loss_manager = CallbackManager(loss_config)
    assert loss_manager.create_early_stopping_callback().monitor_op is np.less
    assert loss_manager.create_best_checkpoint_callback().monitor_op is np.less
    assert loss_manager.create_best_checkpoint_callback().best == float("inf")
    assert loss_manager.create_reduce_lr_callback().mode == "min"
    logger.info("[3/4] early_stopping_metric='val_loss' correctly switches every callback's mode to 'min' -- OK")

    # --- 4. Callback list generation ---
    full_list = manager.get_callbacks()
    assert len(full_list) == 6, f"expected 5 base callbacks + TensorBoard = 6, got {len(full_list)}"
    assert isinstance(full_list[0], tf_keras.callbacks.ModelCheckpoint)
    assert isinstance(full_list[-1], tf_keras.callbacks.TensorBoard)

    no_tensorboard_list = manager.get_callbacks(include_tensorboard=False)
    assert len(no_tensorboard_list) == 5
    assert not any(isinstance(cb, tf_keras.callbacks.TensorBoard) for cb in no_tensorboard_list)
    logger.info(
        "[4/4] get_callbacks() returns %d callbacks (6 with TensorBoard, 5 without) -- OK", len(full_list)
    )

    logger.info("CallbackManager smoke test passed.")
