"""Evaluation metrics for RetailEdge MoViNet-A0 training.

Defines `MetricsManager`, which tracks accuracy plus per-class and macro
precision/recall/F1 via a running confusion matrix. Model compilation,
losses, callbacks, transfer learning, and training loops are out of scope
here -- `train.py` calls `update_state()` per batch and `result()` at
epoch end.

Why a confusion matrix instead of `tf.keras.metrics.Precision`/`Recall`
directly: verified empirically, not assumed -- feeding this project's
sparse integer labels (shape `(batch,)`) and multi-class logits (shape
`(batch, num_classes)`) into `tf.keras.metrics.Precision()` doesn't just
give questionable numbers, it raises `InvalidArgumentError` (incompatible
shapes), because that metric is built around binary/per-unit-threshold
semantics, not a mutually-exclusive multi-class softmax classifier. A
confusion matrix built from `argmax(y_pred)` vs. `y_true` -- the same
decision rule `SparseCategoricalAccuracy` already uses -- gives correct
per-class TP/FP/FN directly, and is what precision, recall, and Macro F1
are all derived from here.

Also verified empirically: this Keras version's built-in metrics expose
`reset_state()` (singular), not `reset_states()` -- Keras 3 renamed it.
`MetricsManager.reset_states()` below is this module's own method (named
to match the requirement), which internally calls the wrapped accuracy
metric's real `reset_state()`.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)


def _safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Elementwise numerator/denominator, returning 0.0 wherever denominator is 0.

    Used for precision/recall/F1: a class that was never predicted (for
    precision) has a 0/0 denominator, which is conventionally treated as 0
    (sklearn's `zero_division=0` default) rather than left undefined --
    distinct from a class with zero *support*, which this module excludes
    from macro averages entirely rather than scoring as 0 (see
    `MetricsManager.result`).
    """
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


class MetricsManager:
    """Tracks accuracy and confusion-matrix-derived precision/recall/F1 for a multi-class classifier.

    Typical usage (mirrors the standard Keras metric lifecycle, per epoch)::

        metrics_manager = MetricsManager(num_classes=7)
        for x_batch, y_batch in val_pipeline:
            y_pred = model(x_batch, training=False)
            metrics_manager.update_state(y_batch, y_pred)
        epoch_metrics = metrics_manager.result()
        metrics_manager.reset_states()
    """

    def __init__(self, num_classes: int, class_names: Optional[list[str]] = None) -> None:
        """
        Args:
            num_classes: Number of classes. Must match the model's output
                dimension (`y_pred.shape[-1]`).
            class_names: Optional display names, ordered by class index
                (e.g. `SequenceDataset.class_names`), used only to label
                per-class results in `result()`. Defaults to string indices
                ("0", "1", ...) if not given.

        Raises:
            ValueError: `num_classes <= 1`, or `class_names` is given but
                its length doesn't match `num_classes`.
        """
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1, got {num_classes}")
        if class_names is not None and len(class_names) != num_classes:
            raise ValueError(
                f"class_names has {len(class_names)} entries but num_classes={num_classes}"
            )

        self.num_classes = num_classes
        self.class_names = list(class_names) if class_names is not None else [str(i) for i in range(num_classes)]

        self._accuracy_metric = tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        self._confusion_matrix = tf.Variable(
            tf.zeros((num_classes, num_classes), dtype=tf.int64),
            trainable=False,
            name="metrics_manager_confusion_matrix",
        )

    def update_state(self, y_true: tf.Tensor, y_pred: tf.Tensor, sample_weight: Optional[tf.Tensor] = None) -> None:
        """Accumulates one batch's predictions into accuracy and the running confusion matrix.

        Args:
            y_true: Sparse integer class labels, shape `(batch,)`.
            y_pred: Model output, shape `(batch, num_classes)` -- logits or
                probabilities, it doesn't matter here since only `argmax`
                is used, and softmax is order-preserving.
            sample_weight: Optional per-example weights, applied to both
                the accuracy metric and the confusion matrix.
        """
        self._accuracy_metric.update_state(y_true, y_pred, sample_weight=sample_weight)

        y_true_flat = tf.reshape(tf.cast(y_true, tf.int64), [-1])
        y_pred_labels = tf.argmax(y_pred, axis=-1, output_type=tf.int64)
        batch_confusion_matrix = tf.math.confusion_matrix(
            labels=y_true_flat,
            predictions=y_pred_labels,
            num_classes=self.num_classes,
            weights=sample_weight,
            dtype=tf.int64,
        )
        self._confusion_matrix.assign_add(batch_confusion_matrix)

    def result(self) -> dict:
        """Computes every tracked metric from the current accumulated state.

        Macro F1 (and macro precision/recall) average only over classes
        with nonzero *support* (at least one true instance seen since the
        last reset) -- a class that never appeared in `y_true` has
        undefined recall (0/0 with no meaningful interpretation) and
        including it as a hard 0 would unfairly drag down the average for
        data the evaluation simply didn't have, rather than reflecting
        model quality. This is exactly the situation several classes hit
        in this project's test split (zero test sequences by design -- see
        the sequence-generation report), so it's handled deliberately, not
        as an edge case afterthought.

        Per-class entries for such classes are `None` (not `0.0`) in
        `per_class_precision`/`per_class_recall`/`per_class_f1`, so "this
        class had no data this evaluation" stays visually distinct from
        "the model was measured and got this class completely wrong."

        Returns:
            A dict with keys `accuracy`, `macro_precision`, `macro_recall`,
            `macro_f1` (all floats), `num_classes_with_support` (int), and
            `per_class_precision`/`per_class_recall`/`per_class_f1`/
            `per_class_support` (each `{class_name: value}`, value being
            `None` for zero-support classes in the first three).
        """
        confusion_matrix = self._confusion_matrix.numpy()

        true_positives = np.diag(confusion_matrix).astype(np.float64)
        predicted_positives = confusion_matrix.sum(axis=0).astype(np.float64)  # column sums
        actual_positives = confusion_matrix.sum(axis=1).astype(np.float64)  # row sums == support

        precision = _safe_divide(true_positives, predicted_positives)
        recall = _safe_divide(true_positives, actual_positives)
        f1 = _safe_divide(2 * precision * recall, precision + recall)

        has_support = actual_positives > 0
        num_classes_with_support = int(has_support.sum())

        if num_classes_with_support > 0:
            macro_precision = float(precision[has_support].mean())
            macro_recall = float(recall[has_support].mean())
            macro_f1 = float(f1[has_support].mean())
        else:
            logger.warning("result() called with zero total support -- has update_state() been called yet?")
            macro_precision = macro_recall = macro_f1 = 0.0

        per_class_precision = {}
        per_class_recall = {}
        per_class_f1 = {}
        per_class_support = {}
        for class_index, class_name in enumerate(self.class_names):
            support = int(actual_positives[class_index])
            per_class_support[class_name] = support
            if support > 0:
                per_class_precision[class_name] = float(precision[class_index])
                per_class_recall[class_name] = float(recall[class_index])
                per_class_f1[class_name] = float(f1[class_index])
            else:
                per_class_precision[class_name] = None
                per_class_recall[class_name] = None
                per_class_f1[class_name] = None

        return {
            "accuracy": float(self._accuracy_metric.result().numpy()),
            "macro_precision": macro_precision,
            "macro_recall": macro_recall,
            "macro_f1": macro_f1,
            "num_classes_with_support": num_classes_with_support,
            "per_class_precision": per_class_precision,
            "per_class_recall": per_class_recall,
            "per_class_f1": per_class_f1,
            "per_class_support": per_class_support,
        }

    def reset_states(self) -> None:
        """Clears all accumulated state (accuracy and the confusion matrix) back to zero."""
        self._accuracy_metric.reset_state()
        self._confusion_matrix.assign(tf.zeros_like(self._confusion_matrix))

    def get_confusion_matrix(self) -> np.ndarray:
        """Returns the current accumulated confusion matrix.

        Returns:
            An `(num_classes, num_classes)` int64 array; `matrix[i, j]` is
            the count of examples with true class `i` predicted as class `j`
            (rows = true label, columns = predicted label).
        """
        return self._confusion_matrix.numpy()


if __name__ == "__main__":
    # Smoke test: (1) metric creation, (2) metric updates, (3) Macro F1
    # correctness on a small hand-computed synthetic example (including a
    # class with zero support, to verify the "handle missing classes
    # safely" requirement), (4) reset behavior.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    # --- 1. Metric creation ---
    manager = MetricsManager(num_classes=3, class_names=["cat", "dog", "bird"])
    assert manager.num_classes == 3
    fresh_result = manager.result()
    assert fresh_result["accuracy"] == 0.0
    assert fresh_result["macro_f1"] == 0.0
    assert fresh_result["num_classes_with_support"] == 0
    logger.info("[1/4] MetricsManager created; fresh result is all-zero -- OK")

    # --- 2. Metric updates ---
    # 4 examples: true=[cat, cat, dog, dog], predicted (via logits/argmax)=[cat, dog, dog, dog]
    # -> "bird" never appears as a true label in this batch (zero support), by design.
    y_true = tf.constant([0, 0, 1, 1])
    y_pred_logits = tf.constant(
        [
            [5.0, 0.0, 0.0],  # predicted cat (correct)
            [0.0, 5.0, 0.0],  # predicted dog (wrong, true=cat)
            [0.0, 5.0, 0.0],  # predicted dog (correct)
            [0.0, 5.0, 0.0],  # predicted dog (correct)
        ]
    )
    manager.update_state(y_true, y_pred_logits)
    cm = manager.get_confusion_matrix()
    expected_cm = np.array([[1, 1, 0], [0, 2, 0], [0, 0, 0]])
    assert np.array_equal(cm, expected_cm), f"confusion matrix mismatch:\n{cm}\nvs expected\n{expected_cm}"
    logger.info("[2/4] update_state() produced the expected confusion matrix -- OK\n%s", cm)

    # --- 3. Macro F1 correctness (hand-computed) ---
    # cat:  TP=1, predicted_positives=1 (col sum) -> precision=1.0; support=2 -> recall=0.5; F1=2*1*0.5/1.5=0.6667
    # dog:  TP=2, predicted_positives=3 (col sum) -> precision=0.6667; support=2 -> recall=1.0; F1=2*.6667*1/1.6667=0.8
    # bird: support=0 -> excluded from macro average entirely (None per-class, not 0.0)
    result = manager.result()
    assert result["per_class_support"]["bird"] == 0
    assert result["per_class_precision"]["bird"] is None, "zero-support class must be None, not 0.0"
    assert result["per_class_recall"]["bird"] is None
    assert result["per_class_f1"]["bird"] is None
    assert result["num_classes_with_support"] == 2, "only cat and dog had any true instances"

    assert abs(result["per_class_precision"]["cat"] - 1.0) < 1e-6
    assert abs(result["per_class_recall"]["cat"] - 0.5) < 1e-6
    assert abs(result["per_class_f1"]["cat"] - (2 / 3)) < 1e-6

    assert abs(result["per_class_precision"]["dog"] - (2 / 3)) < 1e-6
    assert abs(result["per_class_recall"]["dog"] - 1.0) < 1e-6
    assert abs(result["per_class_f1"]["dog"] - 0.8) < 1e-6

    expected_macro_f1 = ((2 / 3) + 0.8) / 2  # average over {cat, dog} only -- bird excluded
    assert abs(result["macro_f1"] - expected_macro_f1) < 1e-6, (
        f"macro_f1={result['macro_f1']}, expected {expected_macro_f1}"
    )
    assert abs(result["accuracy"] - 0.75) < 1e-6, "3 of 4 predictions correct"
    logger.info(
        "[3/4] Macro F1=%.4f matches hand-computed value (bird's zero support correctly excluded) -- OK",
        result["macro_f1"],
    )

    # --- 4. Reset behavior ---
    manager.reset_states()
    reset_result = manager.result()
    assert reset_result["accuracy"] == 0.0
    assert reset_result["macro_f1"] == 0.0
    assert reset_result["num_classes_with_support"] == 0
    assert np.array_equal(manager.get_confusion_matrix(), np.zeros((3, 3), dtype=np.int64))
    logger.info("[4/4] reset_states() cleared accuracy, confusion matrix, and macro F1 back to zero -- OK")

    logger.info("MetricsManager smoke test passed.")
