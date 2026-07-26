"""Training orchestrator for RetailEdge MoViNet-A0: two-stage transfer learning via model.fit().

Wires together every previously-built module -- `SequenceDataset`,
`data_pipeline`, `MoViNetModelBuilder`, `TransferLearningManager`,
`LossManager`, `MetricsManager`, `CallbackManager` -- into the two-stage
training run:

    Stage 1 (head warmup):  freeze backbone, train head only, fixed epochs.
    Stage 2 (fine-tune):    unfreeze top N backbone blocks, recompile at a
                             lower LR, train with early stopping.

This module contains no architecture, loss, metric, or callback
*definitions* of its own -- those all come from the manager classes it
calls. Its only original logic is orchestration, plus one small bridging
callback (`_ValidationMacroMetricsCallback`) needed because `MetricsManager`'s
Macro F1 has no native Keras equivalent for `model.fit()` to compute
automatically.

Three things below were verified empirically before relying on them, not
assumed:

- `tf_keras.callbacks.ModelCheckpoint.best` is a plain, settable instance
  attribute (confirmed via direct construction + assignment). Since Stage 1
  and Stage 2 each get their own `model.fit()` call, a fresh `ModelCheckpoint`
  for Stage 2 would otherwise start from "no best yet" and could silently
  overwrite a good Stage 1 checkpoint with a worse Stage 2 epoch -- so
  Stage 2's checkpoint callback has its `.best` seeded from Stage 1's result.
- Keras's `Model.fit()` appends its own `History` callback *after* the
  user-supplied callback list, so a callback placed first that injects keys
  into `logs` (this module's `_ValidationMacroMetricsCallback`) is captured
  correctly in the returned `History.history` -- verified in this module's
  smoke test, not just assumed from documented callback ordering.
- `model.compile(optimizer=..., metrics=...)` requires the optimizer and
  metric objects to come from `tf_keras` (the Keras 2 compatibility package
  MoViNet is built on), not `tf.keras` (Keras 3 in this TensorFlow version)
  -- confirmed by an `AttributeError` deep in TF's distribute-strategy
  variable-creation-scope tracking when a Keras 3 `AdamW` optimizer was
  compiled against the real `MovinetClassifier`. This is the same
  tf.keras-vs-tf_keras class-hierarchy split already found and fixed in
  `transfer_learning.py`, surfacing here for optimizers/metrics instead of
  `isinstance` checks. Losses are unaffected -- verified separately -- since
  Keras only needs a loss to be callable, with no distribute-strategy-aware
  variable creation involved, so `LossManager`'s Keras-3-based loss object
  works unmodified.

Post-review fixes (architectural review before the first real Kaggle run):

- `_restore_best_weights` reloads `best.weights.h5` before the final
  evaluation. Without it, `final_val_metrics` could silently describe a
  different model than the one actually saved as "best": Stage 2's
  `EarlyStopping(restore_best_weights=True)` only knows about Stage 2's own
  trajectory, so if Stage 2 never beats Stage 1's seeded best, the in-memory
  model after `fit()` is Stage 2's best epoch, while `best.weights.h5` on
  disk correctly still holds Stage 1's (better) weights.
- `_save_run_config` writes `run_config.json` at the very start of
  `run_training()`, via `TrainingConfig.to_dict()` -- so every run's full
  hyperparameters are on disk even if the run fails partway through.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Optional

import numpy as np
import psutil
import tensorflow as tf
import tf_keras

from training.callbacks import CallbackManager
from training.config import TrainingConfig
from training.data_pipeline import build_training_pipeline, build_validation_pipeline
from training.dataset import SequenceDataset
from training.losses import LossManager
from training.metrics import MetricsManager
from training.model import MoViNetModelBuilder
from training.transfer_learning import TransferLearningManager

logger = logging.getLogger(__name__)

# Mirrors TrainingConfig._ALLOWED_EARLY_STOPPING_METRICS / callbacks.py's
# _MODE_BY_METRIC -- duplicated here (rather than importing callbacks.py's
# private constant across a module boundary) because it's a small, closed,
# already-validated set, not an arbitrary business rule.
_MODE_BY_METRIC = {"val_macro_f1": "max", "val_accuracy": "max", "val_loss": "min"}


class MemoryLogger(tf.keras.callbacks.Callback):
    """Prints process RAM before/after each epoch for training memory monitoring."""

    def on_train_begin(self, logs=None):
        print("\n========== MEMORY MONITOR ==========")

    def on_epoch_begin(self, epoch, logs=None):
        ram = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        print(f"RAM BEFORE Epoch {epoch+1}: {ram:.2f} GB")

    def on_epoch_end(self, epoch, logs=None):
        ram = psutil.Process(os.getpid()).memory_info().rss / (1024**3)
        print(f"RAM AFTER Epoch {epoch+1}: {ram:.2f} GB")
        print("=" * 60)


class _ValidationMacroMetricsCallback(tf_keras.callbacks.Callback):
    """Injects MetricsManager-based validation metrics into `logs` at each epoch's end.

    `model.fit()` computes `val_loss` and any `model.compile(metrics=...)`
    metrics (e.g. accuracy) automatically when `validation_data` is given.
    Macro F1/precision/recall have no built-in Keras equivalent --
    `MetricsManager` computes them from a confusion matrix instead -- so
    this callback runs the validation pipeline once per epoch itself,
    updates a `MetricsManager`, and writes `val_macro_f1`,
    `val_macro_precision`, `val_macro_recall` into `logs` so
    checkpointing/early-stopping/LR-reduction callbacks (which read
    `config.early_stopping_metric` from `logs`) can see them.

    Must be placed *first* in the callback list passed to `model.fit()` so
    those downstream callbacks observe the injected keys in the same epoch.
    """

    def __init__(self, val_pipeline: tf.data.Dataset, metrics_manager: MetricsManager) -> None:
        super().__init__()
        self._val_pipeline = val_pipeline
        self._metrics_manager = metrics_manager

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        if logs is None:
            logs = {}
        result = _compute_validation_metrics(self.model, self._val_pipeline, self._metrics_manager)
        logs["val_macro_f1"] = result["macro_f1"]
        logs["val_macro_precision"] = result["macro_precision"]
        logs["val_macro_recall"] = result["macro_recall"]


def _compute_validation_metrics(
    model: tf.keras.Model, val_pipeline: tf.data.Dataset, metrics_manager: MetricsManager
) -> dict:
    """Runs `val_pipeline` through `model` once and returns `MetricsManager.result()`.

    Shared by `_ValidationMacroMetricsCallback` (per-epoch monitoring
    signal) and the final post-training evaluation step, so the two never
    compute this differently.
    """
    metrics_manager.reset_states()
    for x_batch, y_batch in val_pipeline:
        y_pred = model(x_batch, training=False)
        metrics_manager.update_state(y_batch, y_pred)
    return metrics_manager.result()


def _best_metric_value(history: dict, metric_name: str) -> Optional[float]:
    """Best value of `metric_name` across an already-completed `History.history` dict, or None if absent."""
    values = history.get(metric_name)
    if not values:
        return None
    return max(values) if _MODE_BY_METRIC[metric_name] == "max" else min(values)


def _restore_best_weights(model: tf.keras.Model, callback_manager: CallbackManager) -> bool:
    """Reloads best.weights.h5 into `model`, so post-training evaluation reflects the actual saved model.

    Needed because Stage 2's `EarlyStopping(restore_best_weights=True)`
    only tracks Stage 2's own trajectory: if Stage 2 never beats Stage 1's
    seeded best, the in-memory model after `_run_stage_two()` returns is
    Stage 2's best epoch, not the better Stage 1 checkpoint that
    `ModelCheckpoint` correctly preserved on disk. Without this reload,
    `final_val_metrics` / `training_history.json` / the printed summary
    could describe a different, possibly worse, model than "best.weights.h5".

    Returns:
        True if weights were reloaded. False if no best checkpoint exists
        yet (logged as a warning, not raised -- this runs at the very end
        of training and shouldn't discard everything else that succeeded;
        evaluation falls back to the model's current in-memory weights).
    """
    best_path = callback_manager.best_checkpoint_path
    if not best_path.is_file():
        logger.warning(
            "No best checkpoint found at %s -- final evaluation will use the model's current "
            "in-memory weights instead, which may not be the best epoch seen.",
            best_path,
        )
        return False

    model.load_weights(str(best_path))
    logger.info("Reloaded best checkpoint from %s for final evaluation", best_path)
    return True


def _save_run_config(config: TrainingConfig) -> Path:
    """Writes the run's full configuration to run_config_path, at the start of training.

    Ties every run's results back to exactly what produced them --
    hyperparameters, paths, class exclusions -- independent of the
    per-epoch history files, which only record metrics. Written first, so
    the record exists even if the run fails partway through.
    """
    config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    config.run_config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")
    logger.info("Wrote run configuration to %s", config.run_config_path)
    return config.run_config_path


# ----------------------------------------------------------------------
# Pipeline construction
# ----------------------------------------------------------------------
def _build_datasets(config: TrainingConfig) -> tuple[SequenceDataset, SequenceDataset]:
    """Builds the train and validation SequenceDatasets. num_classes comes from the train one."""
    train_dataset = SequenceDataset.from_config(config, split="train")
    val_dataset = SequenceDataset.from_config(config, split="val")
    return train_dataset, val_dataset


def _build_pipelines(
    train_dataset: SequenceDataset, val_dataset: SequenceDataset, config: TrainingConfig
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    """Wraps both SequenceDatasets into tf.data pipelines (train: shuffled+augmented, val: neither)."""
    train_pipeline = build_training_pipeline(train_dataset, config)
    val_pipeline = build_validation_pipeline(val_dataset, config)
    return train_pipeline, val_pipeline


def _build_model(config: TrainingConfig, num_classes: int) -> tf.keras.Model:
    """Builds MoViNet-A0 with the pretrained Kinetics-600 backbone and a fresh num_classes head."""
    return MoViNetModelBuilder(config, num_classes=num_classes).build_model()


def _compile_model(model: tf.keras.Model, loss_manager: LossManager, learning_rate: float, weight_decay: float) -> None:
    """(Re)compiles `model` with AdamW at `learning_rate`, the configured loss, and accuracy tracked natively.

    Called once per stage (not just once overall) since each stage uses a
    different learning rate and, in Stage 2, a different set of trainable
    variables -- Keras only recomputes which variables an optimizer updates
    at compile time, so a stage that changes `.trainable` flags (via
    `TransferLearningManager`) must be followed by a fresh compile.

    Optimizer and metric come from `tf_keras`, not `tf.keras` -- see module
    docstring; `model` is a `tf_keras`-based `MovinetClassifier`, and a
    Keras 3 optimizer object fails deep inside distribute-strategy variable
    tracking when compiled against it. The loss from `LossManager` is
    unaffected by this and is used as-is.
    """
    optimizer = tf_keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    model.compile(
        optimizer=optimizer,
        loss=loss_manager.get_loss(),
        metrics=[tf_keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )


# ----------------------------------------------------------------------
# The two training stages
# ----------------------------------------------------------------------
def _run_stage_one(
    model: tf.keras.Model,
    transfer_learning_manager: TransferLearningManager,
    loss_manager: LossManager,
    callback_manager: CallbackManager,
    metrics_manager: MetricsManager,
    train_pipeline: tf.data.Dataset,
    val_pipeline: tf.data.Dataset,
    config: TrainingConfig,
) -> tf_keras.callbacks.History:
    """Stage 1: freeze the backbone, train the classifier head for a fixed number of epochs.

    No EarlyStopping/ReduceLROnPlateau here -- Stage 1 is a short, fixed-
    length calibration step by design (see the training architecture
    record), not something meant to converge/plateau on its own.
    """
    transfer_learning_manager.freeze_backbone()
    _compile_model(model, loss_manager, config.phase_a_learning_rate, config.weight_decay)

    callbacks: list[tf_keras.callbacks.Callback] = [
        MemoryLogger(),
        _ValidationMacroMetricsCallback(val_pipeline, metrics_manager),
        callback_manager.create_best_checkpoint_callback(),
        callback_manager.create_last_checkpoint_callback(),
        callback_manager.create_csv_logger_callback(),
        callback_manager.create_tensorboard_callback(),
    ]

    logger.info(
        "Stage 1 (head warmup): %d epoch(s), lr=%s, backbone frozen",
        config.phase_a_epochs,
        config.phase_a_learning_rate,
    )
    return model.fit(
        train_pipeline,
        validation_data=val_pipeline,
        epochs=config.phase_a_epochs,
        callbacks=callbacks,
        class_weight=loss_manager.get_class_weights(),
        verbose=2,
    )


def _run_stage_two(
    model: tf.keras.Model,
    transfer_learning_manager: TransferLearningManager,
    loss_manager: LossManager,
    callback_manager: CallbackManager,
    metrics_manager: MetricsManager,
    train_pipeline: tf.data.Dataset,
    val_pipeline: tf.data.Dataset,
    config: TrainingConfig,
    initial_epoch: int,
    best_metric_so_far: Optional[float],
) -> tf_keras.callbacks.History:
    """Stage 2: unfreeze the top N backbone blocks, recompile at a lower LR, fine-tune with early stopping.

    Args:
        initial_epoch: Where Stage 1 left off (`len(history_stage_one.epoch)`),
            so the CSV history / TensorBoard timeline is continuous across
            both stages instead of restarting at epoch 0.
        best_metric_so_far: Stage 1's best value of `config.early_stopping_metric`,
            if any. Seeded into Stage 2's checkpoint callback so it can't
            silently overwrite a good Stage 1 checkpoint with a worse Stage 2
            epoch -- see module docstring.
    """
    transfer_learning_manager.unfreeze_top_layers(config.phase_b_unfrozen_blocks)
    _compile_model(model, loss_manager, config.phase_b_learning_rate, config.weight_decay)

    best_checkpoint_callback = callback_manager.create_best_checkpoint_callback()
    if best_metric_so_far is not None:
        best_checkpoint_callback.best = best_metric_so_far

    callbacks: list[tf_keras.callbacks.Callback] = [
        MemoryLogger(),
        _ValidationMacroMetricsCallback(val_pipeline, metrics_manager),
        best_checkpoint_callback,
        callback_manager.create_last_checkpoint_callback(),
        callback_manager.create_early_stopping_callback(),
        callback_manager.create_reduce_lr_callback(),
        callback_manager.create_csv_logger_callback(),
        callback_manager.create_tensorboard_callback(),
    ]

    final_epoch = initial_epoch + config.phase_b_max_epochs
    logger.info(
        "Stage 2 (fine-tune): up to %d epoch(s) (starting at epoch %d), lr=%s, top %d block(s) unfrozen",
        config.phase_b_max_epochs,
        initial_epoch,
        config.phase_b_learning_rate,
        config.phase_b_unfrozen_blocks,
    )
    return model.fit(
        train_pipeline,
        validation_data=val_pipeline,
        epochs=final_epoch,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        class_weight=loss_manager.get_class_weights(),
        verbose=2,
    )


# ----------------------------------------------------------------------
# History / summary
# ----------------------------------------------------------------------
def _json_safe(value: object) -> object:
    """Recursively converts numpy scalar types (e.g. ReduceLROnPlateau's float32 'lr' in history) to native Python types.

    `json.dumps` can't serialize `numpy.generic` subclasses (float32,
    int64, ...) directly -- confirmed by the exact `TypeError` this
    function exists to avoid, hit on `history.history['lr']`, which
    `ReduceLROnPlateau` populates as `np.float32`.
    """
    if isinstance(value, dict):
        return {key: _json_safe(v) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _save_training_history(
    config: TrainingConfig,
    history_stage_one: tf_keras.callbacks.History,
    history_stage_two: tf_keras.callbacks.History,
    final_val_metrics: dict,
) -> Path:
    """Writes a consolidated JSON history (both stages + final validation metrics).

    Complements (does not replace) the flat, per-epoch CSV that
    `CallbackManager`'s `CSVLogger` already writes incrementally across
    both stages -- this JSON groups the same numbers by stage and adds the
    final evaluation, for easier programmatic access later.
    """
    history_path = config.checkpoint_dir / "training_history.json"
    payload = _json_safe(
        {
            "run_id": config.run_id,
            "stage_1": history_stage_one.history,
            "stage_2": history_stage_two.history,
            "final_validation_metrics": final_val_metrics,
        }
    )
    history_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Wrote training history to %s", history_path)
    return history_path


def _print_summary(
    config: TrainingConfig,
    history_stage_one: tf_keras.callbacks.History,
    history_stage_two: tf_keras.callbacks.History,
    final_val_metrics: dict,
    callback_manager: CallbackManager,
) -> None:
    """Prints a concise, human-readable summary of the completed run."""
    total_epochs = len(history_stage_one.epoch) + len(history_stage_two.epoch)
    best_metric = _best_metric_value(history_stage_two.history, config.early_stopping_metric)
    if best_metric is None:
        best_metric = _best_metric_value(history_stage_one.history, config.early_stopping_metric)

    lines = [
        "",
        "=" * 60,
        f"RetailEdge training run '{config.run_id}' complete",
        "=" * 60,
        f"Stage 1 epochs run: {len(history_stage_one.epoch)}",
        f"Stage 2 epochs run: {len(history_stage_two.epoch)}",
        f"Total epochs: {total_epochs}",
        f"Best {config.early_stopping_metric}: {best_metric}",
        f"Final validation accuracy: {final_val_metrics['accuracy']:.4f}",
        f"Final validation macro F1: {final_val_metrics['macro_f1']:.4f} "
        f"({final_val_metrics['num_classes_with_support']} class(es) with support)",
        f"Best checkpoint: {callback_manager.best_checkpoint_path}",
        "=" * 60,
        "",
    ]
    logger.info("\n".join(lines))


# ----------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------
def run_training(config: TrainingConfig) -> dict:
    """Runs the complete two-stage RetailEdge training pipeline.

    Args:
        config: The run's TrainingConfig. Every hyperparameter (batch size,
            learning rates, epoch counts, callback settings) is read from
            this -- nothing here is hardcoded.

    Returns:
        A dict with keys `history_stage_one`, `history_stage_two` (each a
        plain `{metric_name: [values...]}` dict), `final_val_metrics` (see
        `MetricsManager.result`), `confusion_matrix` (the `(num_classes,
        num_classes)` array underlying `final_val_metrics`, rows=true /
        cols=predicted), `class_names` (index-ordered, for labeling it),
        `best_checkpoint_path`, `history_json_path`, and `run_config_path`.
    """
    logger.info("Starting RetailEdge training run '%s'", config.run_id)
    run_config_path = _save_run_config(config)

    train_dataset, val_dataset = _build_datasets(config)
    train_pipeline, val_pipeline = _build_pipelines(train_dataset, val_dataset, config)
    num_classes = train_dataset.num_classes
    logger.info("num_classes=%d (from labels.json, via SequenceDataset)", num_classes)

    model = _build_model(config, num_classes)
    transfer_learning_manager = TransferLearningManager(model)
    loss_manager = LossManager(config)
    metrics_manager = MetricsManager(num_classes=num_classes, class_names=train_dataset.class_names)
    callback_manager = CallbackManager(config)

    history_stage_one = _run_stage_one(
        model, transfer_learning_manager, loss_manager, callback_manager, metrics_manager,
        train_pipeline, val_pipeline, config,
    )
    best_after_stage_one = _best_metric_value(history_stage_one.history, config.early_stopping_metric)

    history_stage_two = _run_stage_two(
        model, transfer_learning_manager, loss_manager, callback_manager, metrics_manager,
        train_pipeline, val_pipeline, config,
        initial_epoch=len(history_stage_one.epoch),
        best_metric_so_far=best_after_stage_one,
    )

    _restore_best_weights(model, callback_manager)

    final_val_metrics = _compute_validation_metrics(model, val_pipeline, metrics_manager)
    # metrics_manager still holds the confusion matrix from the call above
    # (_compute_validation_metrics resets it at the start of each call, so
    # this reflects exactly the final_val_metrics evaluation, nothing later).
    confusion_matrix = metrics_manager.get_confusion_matrix()
    history_json_path = _save_training_history(config, history_stage_one, history_stage_two, final_val_metrics)
    _print_summary(config, history_stage_one, history_stage_two, final_val_metrics, callback_manager)

    return {
        "history_stage_one": history_stage_one.history,
        "history_stage_two": history_stage_two.history,
        "final_val_metrics": final_val_metrics,
        "confusion_matrix": confusion_matrix,
        "class_names": train_dataset.class_names,
        "best_checkpoint_path": callback_manager.best_checkpoint_path,
        "history_json_path": history_json_path,
        "run_config_path": run_config_path,
    }


if __name__ == "__main__":
    # Smoke test: (1) the full pipeline builds successfully, (2) model
    # compilation succeeds, (3) a single forward pass runs, (4) the
    # training pipeline reaches model.fit() successfully for both stages,
    # (5) the best-checkpoint reload (H1 fix) actually restores the saved
    # weights, (6) run_config.json (item 3) is written correctly.
    #
    # Uses the real dataset/model/checkpoint (not mocks), but truncates the
    # tf.data pipelines to a couple of batches via .take() and runs 1 epoch
    # per stage, so this finishes in seconds rather than replicating a full
    # training run -- exactly what "a very short run is sufficient" asks for.
    from pathlib import Path as _Path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    smoke_config = TrainingConfig.for_local(
        run_id="train_smoke_test",
        kinetics_checkpoint_path=_Path("models/pretrained/movinet_a0_base"),
        batch_size=2,
        phase_a_epochs=1,
        phase_b_max_epochs=1,
        phase_b_unfrozen_blocks=1,
    )

    # --- 0. H3: input_root path resolution, against real files ---
    # input_root=None (default) must resolve identically to before this
    # fix existed (falls back to project_root) -- proves local dev is unbroken.
    assert smoke_config.input_root is None
    assert smoke_config.train_sequences_path == smoke_config.project_root / "data/processed/sequences/train_sequences.csv"
    assert smoke_config.train_sequences_path.is_file()

    # Setting input_root to a *different* (but equivalent) absolute path must
    # still resolve to the real manifests -- proves cross-root resolution
    # actually works, not just falls through by accident.
    input_root_config = TrainingConfig.for_local(
        run_id="train_smoke_test_input_root",
        project_root=_Path("."),
        input_root=_Path(".").resolve(),
    )
    assert input_root_config.train_sequences_path.is_absolute()
    assert input_root_config.train_sequences_path.is_file(), "input_root-resolved sequence manifest must exist"
    assert input_root_config.train_sequences_path == _Path(".").resolve() / "data/processed/sequences/train_sequences.csv"
    # Outputs (models_dir-derived paths) must stay on project_root, unaffected by input_root.
    assert input_root_config.checkpoint_dir == _Path(".") / "models" / "checkpoints" / "train_smoke_test_input_root"
    logger.info("[0/6] H3: input_root correctly resolves dataset-input paths independent of project_root -- OK")

    # --- 1. Full pipeline builds successfully ---
    run_config_path = _save_run_config(smoke_config)
    train_dataset, val_dataset = _build_datasets(smoke_config)
    full_train_pipeline, full_val_pipeline = _build_pipelines(train_dataset, val_dataset, smoke_config)
    train_pipeline = full_train_pipeline.take(2)
    val_pipeline = full_val_pipeline.take(2)
    num_classes = train_dataset.num_classes

    model = _build_model(smoke_config, num_classes)
    transfer_learning_manager = TransferLearningManager(model)
    loss_manager = LossManager(smoke_config)
    metrics_manager = MetricsManager(num_classes=num_classes, class_names=train_dataset.class_names)
    callback_manager = CallbackManager(smoke_config)
    logger.info("[1/6] Full pipeline (datasets, tf.data pipelines, model, all managers) built -- OK")

    # --- 2. Model compilation succeeds ---
    transfer_learning_manager.freeze_backbone()
    _compile_model(model, loss_manager, smoke_config.phase_a_learning_rate, smoke_config.weight_decay)
    assert model.optimizer is not None and model.loss is not None
    logger.info("[2/6] Model compiled (AdamW, lr=%s) -- OK", smoke_config.phase_a_learning_rate)

    # --- 3. A single forward pass runs ---
    sample_clips, sample_labels = next(iter(train_pipeline))
    sample_output = model(sample_clips, training=False)
    assert sample_output.shape == (sample_clips.shape[0], num_classes)
    logger.info("[3/6] Forward pass output shape %s -- OK", tuple(sample_output.shape))

    # --- 4. The training pipeline reaches model.fit() successfully (both stages) ---
    history_one = _run_stage_one(
        model, transfer_learning_manager, loss_manager, callback_manager, metrics_manager,
        train_pipeline, val_pipeline, smoke_config,
    )
    assert "loss" in history_one.history and "val_loss" in history_one.history
    assert "val_macro_f1" in history_one.history, (
        "the bridging callback's injected key must appear in History.history -- "
        "confirms it runs before Keras's own History callback captures logs"
    )
    logger.info(
        "[4/6] Stage 1 model.fit() completed: %s -- OK",
        {k: round(v[-1], 4) for k, v in history_one.history.items()},
    )

    best_after_one = _best_metric_value(history_one.history, smoke_config.early_stopping_metric)
    history_two = _run_stage_two(
        model, transfer_learning_manager, loss_manager, callback_manager, metrics_manager,
        train_pipeline, val_pipeline, smoke_config,
        initial_epoch=len(history_one.epoch),
        best_metric_so_far=best_after_one,
    )
    assert "val_macro_f1" in history_two.history
    assert history_two.epoch == [len(history_one.epoch)], (
        f"stage 2 should continue epoch numbering from stage 1, got {history_two.epoch}"
    )
    logger.info(
        "[4/6] Stage 2 model.fit() completed (epoch numbering continued from %d): %s -- OK",
        len(history_one.epoch),
        {k: round(v[-1], 4) for k, v in history_two.history.items()},
    )

    # --- 5. H1: best-checkpoint reload actually restores the saved weights ---
    # Snapshot in-memory weights right after Stage 2 (before reload), then
    # independently load best.weights.h5 into a *second*, freshly-built
    # model and compare -- proves _restore_best_weights doesn't just "run
    # without error" but genuinely changes model to match the saved file,
    # not merely leaves whatever Stage 2's EarlyStopping happened to restore.
    before_restore = model.get_weights()[0].copy()
    restored = _restore_best_weights(model, callback_manager)
    assert restored is True, "best.weights.h5 must exist after Stage 1 ran at least one epoch"
    after_restore = model.get_weights()[0]

    verification_model = _build_model(smoke_config, num_classes)
    verification_model.load_weights(str(callback_manager.best_checkpoint_path))
    assert np.allclose(after_restore, verification_model.get_weights()[0]), (
        "model's weights after _restore_best_weights must exactly match an independent "
        "load of best.weights.h5"
    )
    logger.info(
        "[5/6] H1: _restore_best_weights() reloaded best.weights.h5; weights changed=%s, "
        "matches independent reload=True -- OK",
        not np.allclose(before_restore, after_restore),
    )

    # --- 6. run_config.json (item 3) and training_history.json are written correctly ---
    assert run_config_path.is_file()
    saved_config = json.loads(run_config_path.read_text(encoding="utf-8"))
    assert saved_config["run_id"] == smoke_config.run_id
    assert saved_config["phase_a_epochs"] == smoke_config.phase_a_epochs
    assert saved_config["input_root"] is None
    assert saved_config == smoke_config.to_dict()

    final_metrics = _compute_validation_metrics(model, val_pipeline, metrics_manager)
    confusion_matrix = metrics_manager.get_confusion_matrix()
    assert confusion_matrix.shape == (num_classes, num_classes)
    assert int(confusion_matrix.sum()) == sum(final_metrics["per_class_support"].values()), (
        "confusion matrix total count must equal the sum of per-class support"
    )
    history_json_path = _save_training_history(smoke_config, history_one, history_two, final_metrics)
    assert history_json_path.is_file()
    _print_summary(smoke_config, history_one, history_two, final_metrics, callback_manager)
    logger.info("[6/6] run_config.json written at start of training and matches TrainingConfig.to_dict() -- OK")

    logger.info("train.py smoke test passed.")
