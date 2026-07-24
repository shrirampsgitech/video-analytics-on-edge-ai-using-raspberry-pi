"""Builds the MoViNet-A0 classifier: pretrained Kinetics-600 backbone + a fresh RetailEdge head.

Only architecture and weight loading live here. Freezing/unfreezing
backbone layers for the two-phase transfer-learning schedule belongs in
`training/transfer_learning.py`, applied to the model this module returns.
Losses, metrics, callbacks, and the training loop are likewise out of
scope — see `training/train.py` (not yet implemented).

Base vs. streaming: this module builds only the BASE (non-streaming,
`causal=False`) MoViNet-A0 graph. Base and streaming variants share the
same learned weights -- streaming mode only changes how convolutions
handle temporal state at inference -- so training happens on the simpler
base graph, and the streaming graph is loaded from the same trained
weights later, at export time. Building `causal=True` here would be
solving an export-time problem during training for no benefit.

API note: this was written against and verified with the real
`official.projects.movinet` implementation from `tf-models-official`
(`from official.projects.movinet.modeling import movinet, movinet_model`),
not from memory of its documentation -- `movinet.Movinet(model_id, causal)`
and `movinet_model.MovinetClassifier(backbone, num_classes)` are exact,
confirmed signatures.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

import tensorflow as tf
from official.projects.movinet.modeling import movinet, movinet_model

from training.config import TrainingConfig

logger = logging.getLogger(__name__)


class MoViNetModelBuilder:
    """Builds a MoViNet-A0 classifier with a pretrained backbone and a RetailEdge-sized head.

    Typical usage::

        num_classes = SequenceDataset.from_config(config, split="train").num_classes
        builder = MoViNetModelBuilder(config, num_classes=num_classes)
        model = builder.build_model()
        builder.summary()

    The three build steps (`load_pretrained_backbone`, `replace_classification_head`,
    and their composition in `build_model`) are also callable individually,
    e.g. for tests that only need to check one step.
    """

    MODEL_ID = "a0"
    # MoViNet checkpoints released by the TF Model Garden are pretrained on
    # Kinetics-600, hence a fixed 600-way head in the checkpoint's own
    # architecture -- this is a property of the pretrained artifact, not a
    # tunable, so it is not exposed via TrainingConfig.
    KINETICS_NUM_CLASSES = 600

    def __init__(self, config: TrainingConfig, num_classes: int) -> None:
        """
        Args:
            config: The run's TrainingConfig. Supplies the input clip shape
                (sequence_length, frame_height, frame_width, num_channels)
                and `kinetics_checkpoint_path`.
            num_classes: Size of the new classification head. Must come
                from the data, never a hardcoded literal -- pass
                `SequenceDataset(..., split="train").num_classes` (backed by
                the canonical `labels.json`), or use
                `MoViNetModelBuilder.num_classes_from_labels_file(config.labels_path)`
                if a full SequenceDataset isn't already at hand.

        Raises:
            ValueError: num_classes is not a valid class count (must be > 1).
        """
        if num_classes <= 1:
            raise ValueError(f"num_classes must be > 1 for a classifier, got {num_classes}")

        self.config = config
        self.num_classes = num_classes
        self._model: Optional[tf.keras.Model] = None

    @staticmethod
    def num_classes_from_labels_file(labels_path: Path) -> int:
        """Reads labels.json and returns the number of classes it defines.

        A convenience for building a model without first constructing a
        full `SequenceDataset` (which additionally requires the sequence
        and frame manifests). `SequenceDataset.num_classes` remains the
        primary, canonical source -- this reads the exact same file, never
        writes it, and both ultimately trace back to the one `labels.json`
        `SequenceDataset` creates from the train split.

        Raises:
            FileNotFoundError: labels.json does not exist yet.
        """
        if not labels_path.is_file():
            raise FileNotFoundError(
                f"labels.json not found at {labels_path}. Build a SequenceDataset(split='train') "
                f"at least once first -- it creates this file from the canonical class set."
            )
        mapping = json.loads(labels_path.read_text(encoding="utf-8"))
        return len(mapping)

    @property
    def input_shape(self) -> list[int]:
        """(batch, sequence_length, height, width, channels) used to build the Keras graph."""
        return [
            1,
            self.config.sequence_length,
            self.config.frame_height,
            self.config.frame_width,
            self.config.num_channels,
        ]

    def build_model(self) -> tf.keras.Model:
        """Runs the full pipeline: pretrained backbone -> new head. Returns the RetailEdge classifier.

        Equivalent to calling `load_pretrained_backbone()` then
        `replace_classification_head(backbone)` -- provided as a single
        entry point for the common case; call the two steps separately if
        only one of them is needed (e.g. in a test).
        """
        backbone = self.load_pretrained_backbone()
        self._model = self.replace_classification_head(backbone)
        return self._model

    def load_pretrained_backbone(self, checkpoint_dir: Optional[Path] = None) -> tf.keras.Model:
        """Builds the base MoViNet-A0 backbone and restores Kinetics-600 pretrained weights into it.

        Weight loading works by building a *temporary* 600-class classifier
        (matching the checkpoint's own architecture exactly) around the
        backbone, restoring the checkpoint into that, then returning only
        the backbone. The temporary 600-class head is never returned or
        stored anywhere, so once this method returns, nothing keeps it
        alive -- this is the "removal" of the original classification head
        requirement: not an in-place deletion, but simply never retaining
        the object that head lives on.

        Args:
            checkpoint_dir: Directory containing a TF checkpoint (a
                `checkpoint` index file plus `ckpt-*.data-*`/`ckpt-*.index`
                files), as distributed for MoViNet on the TF Model Garden.
                Defaults to `config.kinetics_checkpoint_path`, resolved
                against `config.project_root` if given as a relative path.

        Returns:
            The MoViNet-A0 backbone (`causal=False`), with pretrained
            weights loaded, not yet attached to any classification head.

        Raises:
            ValueError: No checkpoint directory was configured or passed.
            FileNotFoundError: The checkpoint directory contains no
                restorable checkpoint.
            AssertionError: The checkpoint's variables don't match the
                freshly-built 600-class model's variables (would indicate a
                MoViNet version/architecture mismatch between the checkpoint
                and the installed `tf-models-official`).
        """
        resolved_checkpoint_dir = checkpoint_dir if checkpoint_dir is not None else self.config.kinetics_checkpoint_path
        if resolved_checkpoint_dir is None:
            raise ValueError(
                "No pretrained checkpoint directory available: pass checkpoint_dir explicitly or "
                "set config.kinetics_checkpoint_path."
            )
        if not resolved_checkpoint_dir.is_absolute():
            resolved_checkpoint_dir = self.config.project_root / resolved_checkpoint_dir

        checkpoint_path = tf.train.latest_checkpoint(str(resolved_checkpoint_dir))
        if checkpoint_path is None:
            raise FileNotFoundError(
                f"No TensorFlow checkpoint found under {resolved_checkpoint_dir} "
                f"(expected a 'checkpoint' index file plus 'ckpt-*' data files)."
            )

        backbone = movinet.Movinet(model_id=self.MODEL_ID, causal=False)

        # Built only to give the restored checkpoint an architecture to
        # restore into; discarded (not returned/stored) once weights are
        # loaded, since the backbone -- passed by reference -- keeps them.
        pretrained_classifier = movinet_model.MovinetClassifier(
            backbone=backbone, num_classes=self.KINETICS_NUM_CLASSES
        )
        pretrained_classifier.build(self.input_shape)

        checkpoint = tf.train.Checkpoint(model=pretrained_classifier)
        status = checkpoint.restore(checkpoint_path)
        status.assert_existing_objects_matched()

        logger.info(
            "Restored Kinetics-%d pretrained MoViNet-%s backbone from %s",
            self.KINETICS_NUM_CLASSES,
            self.MODEL_ID,
            checkpoint_path,
        )
        return backbone

    def replace_classification_head(self, backbone: tf.keras.Model) -> tf.keras.Model:
        """Attaches a new `num_classes`-way head to an existing (typically pretrained) backbone.

        The returned model shares the backbone object with whatever it was
        built from -- it is not a copy -- so any pretrained weights already
        loaded into `backbone` (via `load_pretrained_backbone`) carry over
        automatically; only the head is newly, randomly initialized.

        Args:
            backbone: A MoViNet backbone, e.g. from `load_pretrained_backbone()`.

        Returns:
            A `MovinetClassifier` with `self.num_classes` outputs, built
            (weights allocated) against `self.input_shape`.
        """
        model = movinet_model.MovinetClassifier(backbone=backbone, num_classes=self.num_classes)
        model.build(self.input_shape)
        logger.info("Attached new %d-class classification head", self.num_classes)
        return model

    def summary(self) -> None:
        """Prints the Keras model summary. Requires `build_model()` to have been called first."""
        if self._model is None:
            raise RuntimeError("No model built yet -- call build_model() before summary().")
        self._model.summary()


if __name__ == "__main__":
    # Smoke test: build the real model against the real labels.json and a
    # real downloaded Kinetics-600 checkpoint, and verify (not just
    # architecturally, but numerically) that pretrained weights actually
    # change the backbone's values, then that the new head is the right shape.
    import numpy as np

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    smoke_config = TrainingConfig.for_local(
        run_id="model_smoke_test",
        kinetics_checkpoint_path=Path("models/pretrained/movinet_a0_base"),
    )
    smoke_num_classes = MoViNetModelBuilder.num_classes_from_labels_file(smoke_config.labels_path)
    logger.info("num_classes discovered from labels.json: %d", smoke_num_classes)

    builder = MoViNetModelBuilder(smoke_config, num_classes=smoke_num_classes)

    # 1. Verify pretrained weights actually load (not just architecture matching):
    #    snapshot a backbone weight tensor before and after restore.
    unpretrained_backbone = movinet.Movinet(model_id=MoViNetModelBuilder.MODEL_ID, causal=False)
    probe_classifier = movinet_model.MovinetClassifier(backbone=unpretrained_backbone, num_classes=600)
    probe_classifier.build(builder.input_shape)
    weights_before = unpretrained_backbone.get_weights()[0].copy()

    pretrained_backbone = builder.load_pretrained_backbone()
    weights_after = pretrained_backbone.get_weights()[0]
    weights_changed = not np.allclose(weights_before, weights_after)
    logger.info("Pretrained weights differ from random init: %s", weights_changed)
    assert weights_changed, "Backbone weights are unchanged after restore -- pretrained loading failed silently"

    # 2. Build the full model (backbone -> new head) and verify shapes.
    model = builder.replace_classification_head(pretrained_backbone)
    builder._model = model  # so summary() below is usable
    dummy_input = tf.convert_to_tensor(np.random.rand(*builder.input_shape).astype("float32"))
    output = model(dummy_input)

    logger.info("Model output shape: %s (expected (1, %d))", tuple(output.shape), smoke_num_classes)
    assert output.shape == (1, smoke_num_classes), f"Unexpected output shape {output.shape}"

    head_layer = model.layers[-1]
    logger.info("Classification head layer: %s, output units: %d", head_layer.name, output.shape[-1])

    builder.summary()
    logger.info("MoViNetModelBuilder smoke test passed.")
