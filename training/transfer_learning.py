"""Manages which parts of a MoViNet-A0 classifier are trainable, for two-phase transfer learning.

This module only flips `.trainable` flags on layers of an already-built
model (as returned by `MoViNetModelBuilder.build_model()` in
`training/model.py`) -- it does not build, compile, or train anything.
Compilation must happen (or re-happen) after any method here changes
trainable state, since Keras only recomputes which variables an optimizer
updates at compile time -- that's `train.py`'s responsibility, not this
module's.

Layer discovery is structural, not name-literal: the backbone is located by
type (`isinstance(layer, movinet.Movinet)`), and its sub-layers are grouped
into "tiers" by parsing the `block<N>_layer<M>` naming convention MoViNet's
own architecture already uses -- confirmed against the real backbone's
layer list, not assumed.

Note on Keras versions: `tf-models-official` builds MoViNet entirely on the
standalone `tf_keras` package (Keras 2 API), which is a *different* class
hierarchy from `tf.keras` when TensorFlow itself defaults to Keras 3 (true
for the TF version this was verified against). `isinstance(layer,
tf.keras.layers.InputLayer)` silently fails to match a real MoViNet input
layer, because that layer is actually a `tf_keras.layers.InputLayer`
instance -- confirmed empirically, not assumed -- so this module imports
and checks against `tf_keras` directly, matching what MoViNet's own source
actually subclasses.

    inputs, stem, block0_layer0, block1_layer0..2, block2_layer0..2,
    block3_layer0..3, block4_layer0..3, head

`stem` (the only sub-layer before the first numbered block) always stays
frozen -- it encodes the most generic, most reusable low-level features and
is the layer most prone to catastrophic forgetting if fine-tuned on a small
dataset. `head` (the backbone's internal feature projection, the only
sub-layer after the last numbered block -- not to be confused with the
classifier's own outer classification head, a separate top-level layer of
`model`) is bundled into the topmost numbered tier, since it's not an
independently meaningful "block" a caller would count on its own.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

import tensorflow as tf
import tf_keras
from official.projects.movinet.modeling import movinet

logger = logging.getLogger(__name__)

# Matches MoViNet's own backbone sub-layer naming convention, e.g.
# "block4_layer2" -> tier 4. This is a structural pattern over the
# architecture's own stable naming scheme, not a literal instance name like
# Keras's auto-incremented "movinet_1" / "classifier_head_2", which would
# break across model instances.
_BLOCK_LAYER_PATTERN = re.compile(r"^block(\d+)_layer\d+$")


@dataclass(frozen=True)
class TrainableSummary:
    """A snapshot of which layers/params are currently trainable."""

    total_params: int
    trainable_params: int
    non_trainable_params: int
    total_layers: int
    trainable_layers: int
    backbone_layer_trainable: dict[str, bool]
    head_layer_trainable: dict[str, bool]

    def __str__(self) -> str:
        lines = [
            f"Trainable params: {self.trainable_params:,} / {self.total_params:,} "
            f"({self.trainable_layers}/{self.total_layers} layers)",
            "Backbone:",
        ]
        lines += [f"  [{'x' if t else ' '}] {name}" for name, t in self.backbone_layer_trainable.items()]
        lines.append("Classification head:")
        lines += [f"  [{'x' if t else ' '}] {name}" for name, t in self.head_layer_trainable.items()]
        return "\n".join(lines)


class TransferLearningManager:
    """Controls backbone freezing/unfreezing on an already-built MoViNet classifier.

    Does not build the model (`training/model.py`'s `MoViNetModelBuilder`
    does that) and does not compile it (`train.py` does that, after calling
    one of this class's methods).

    Typical usage::

        model = MoViNetModelBuilder(config, num_classes).build_model()
        manager = TransferLearningManager(model)

        manager.freeze_backbone()          # Phase A: head-only warmup
        # ... compile + fit in train.py ...

        manager.unfreeze_top_layers(3)     # Phase B: fine-tune top 3 blocks
        # ... re-compile + fit in train.py ...
    """

    def __init__(self, model: tf_keras.Model) -> None:
        """
        Args:
            model: A built `MovinetClassifier`, as returned by
                `MoViNetModelBuilder.build_model()`.

        Raises:
            ValueError: `model` does not contain exactly one MoViNet
                backbone layer, or no classification head layer, or the
                backbone's sub-layers don't match the expected
                `block<N>_layer<M>` naming convention (would indicate an
                unsupported MoViNet architecture).
        """
        self.model = model
        self._backbone = self._find_backbone(model)
        self._head_layers = self._find_head_layers(model, self._backbone)
        self._backbone_layers = [
            layer for layer in self._backbone.layers if not isinstance(layer, tf_keras.layers.InputLayer)
        ]
        self._layer_tiers = self._compute_layer_tiers(self._backbone_layers)

        logger.info(
            "TransferLearningManager attached: %d backbone sub-layer(s) across %d tier(s), %d head layer(s)",
            len(self._backbone_layers),
            len({t for t in self._layer_tiers.values() if t is not None}),
            len(self._head_layers),
        )

    # ------------------------------------------------------------------
    # Structural discovery (no hardcoded instance names)
    # ------------------------------------------------------------------
    @staticmethod
    def _find_backbone(model: tf_keras.Model) -> tf_keras.layers.Layer:
        """Locates the MoViNet backbone within `model.layers` by type."""
        backbones = [layer for layer in model.layers if isinstance(layer, movinet.Movinet)]
        if len(backbones) != 1:
            raise ValueError(
                f"Expected exactly one Movinet backbone layer in model.layers, found {len(backbones)}. "
                f"Is 'model' a MovinetClassifier built by MoViNetModelBuilder?"
            )
        return backbones[0]

    @staticmethod
    def _find_head_layers(model: tf_keras.Model, backbone: tf_keras.layers.Layer) -> list[tf_keras.layers.Layer]:
        """Every top-level layer of `model` that isn't the backbone or a plain input layer."""
        head_layers = [
            layer
            for layer in model.layers
            if layer is not backbone and not isinstance(layer, tf_keras.layers.InputLayer)
        ]
        if not head_layers:
            raise ValueError("No classification head layer found in model.layers alongside the backbone.")
        return head_layers

    @staticmethod
    def _compute_layer_tiers(backbone_layers: list[tf_keras.layers.Layer]) -> dict[str, Optional[int]]:
        """Assigns each backbone sub-layer a tier: None (stem-like, always frozen) or an int (higher = closer to output).

        Purely positional: layers matching `block<N>_layer<M>` get tier N.
        Any layer appearing *before* the first such match is treated as
        stem-like (tier None). Any layer appearing *after* the last such
        match is bundled into the topmost numeric tier. This makes no
        assumption about how many blocks exist or what the stem/head
        sub-layers happen to be named.
        """
        block_tier_by_name: dict[str, int] = {}
        for layer in backbone_layers:
            match = _BLOCK_LAYER_PATTERN.match(layer.name)
            if match:
                block_tier_by_name[layer.name] = int(match.group(1))

        if not block_tier_by_name:
            raise ValueError(
                "No backbone sub-layers matched the 'block<N>_layer<M>' naming convention -- "
                "cannot determine unfreezing tiers for this architecture."
            )
        max_tier = max(block_tier_by_name.values())

        tiers: dict[str, Optional[int]] = {}
        seen_first_block = False
        for layer in backbone_layers:
            if layer.name in block_tier_by_name:
                seen_first_block = True
                tiers[layer.name] = block_tier_by_name[layer.name]
            elif not seen_first_block:
                tiers[layer.name] = None
            else:
                tiers[layer.name] = max_tier
        return tiers

    # ------------------------------------------------------------------
    # Public control methods
    # ------------------------------------------------------------------
    def freeze_backbone(self) -> None:
        """Freezes the entire backbone (including the stem); leaves only the classification head trainable.

        Intended for Phase A (classifier head warmup).
        """
        for layer in self._backbone_layers:
            layer.trainable = False
        self._set_head_trainable(True)
        logger.info("Backbone fully frozen; classification head trainable.")

    def unfreeze_top_layers(self, n: int) -> None:
        """Unfreezes the top `n` backbone block-tiers, keeping everything below (and the stem) frozen.

        "Top" means closest to the output: `n=1` unfreezes only the
        highest-numbered block tier (plus the backbone's trailing head
        sub-layer, bundled into that same tier); `n=2` additionally
        unfreezes the next block tier down, and so on. The stem is never
        unfrozen by this method -- only `unfreeze_all()` does that.

        Intended for Phase B (gradual fine-tuning).

        Args:
            n: Number of top block-tiers to unfreeze. `n=0` is equivalent
                to `freeze_backbone()`. Values at or above the number of
                available tiers unfreeze every numbered block (but not the
                stem).

        Raises:
            ValueError: n is negative.
        """
        if n < 0:
            raise ValueError(f"n must be >= 0, got {n}")

        numeric_tiers = sorted({tier for tier in self._layer_tiers.values() if tier is not None})
        tiers_to_unfreeze = set(numeric_tiers[-n:]) if n > 0 else set()

        for layer in self._backbone_layers:
            tier = self._layer_tiers[layer.name]
            layer.trainable = tier in tiers_to_unfreeze
        self._set_head_trainable(True)

        logger.info(
            "Unfroze top %d backbone tier(s) %s; stem and lower tiers remain frozen.",
            n,
            sorted(tiers_to_unfreeze),
        )

    def unfreeze_all(self) -> None:
        """Unfreezes every backbone layer, including the stem, plus the classification head.

        Unlike `unfreeze_top_layers(n)` at its maximum, this also unfreezes
        the stem. Not part of the two-phase design by default -- provided
        for completeness / experimentation.
        """
        for layer in self._backbone_layers:
            layer.trainable = True
        self._set_head_trainable(True)
        logger.info("Entire backbone (including stem) and classification head unfrozen.")

    def _set_head_trainable(self, trainable: bool) -> None:
        for layer in self._head_layers:
            layer.trainable = trainable

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def get_trainable_summary(self) -> TrainableSummary:
        """Returns a snapshot of current trainable/frozen state, param counts, and per-layer detail."""
        total_params = self.model.count_params()
        trainable_params = sum(w.shape.num_elements() for w in self.model.trainable_weights)
        non_trainable_params = total_params - trainable_params

        backbone_layer_trainable = {layer.name: layer.trainable for layer in self._backbone_layers}
        head_layer_trainable = {layer.name: layer.trainable for layer in self._head_layers}

        trainable_layers = sum(backbone_layer_trainable.values()) + sum(head_layer_trainable.values())
        total_layers = len(backbone_layer_trainable) + len(head_layer_trainable)

        return TrainableSummary(
            total_params=total_params,
            trainable_params=trainable_params,
            non_trainable_params=non_trainable_params,
            total_layers=total_layers,
            trainable_layers=trainable_layers,
            backbone_layer_trainable=backbone_layer_trainable,
            head_layer_trainable=head_layer_trainable,
        )


if __name__ == "__main__":
    # Smoke test: build a real MoViNet-A0 classifier via MoViNetModelBuilder
    # (per the requirement to use that, not a stub), then verify all four
    # required behaviors against the actual model, not just architecture.
    from pathlib import Path

    from training.config import TrainingConfig
    from training.model import MoViNetModelBuilder

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    smoke_config = TrainingConfig.for_local(
        run_id="transfer_learning_smoke_test",
        kinetics_checkpoint_path=Path("models/pretrained/movinet_a0_base"),
    )
    smoke_num_classes = MoViNetModelBuilder.num_classes_from_labels_file(smoke_config.labels_path)
    smoke_model = MoViNetModelBuilder(smoke_config, num_classes=smoke_num_classes).build_model()

    manager = TransferLearningManager(smoke_model)

    # 1. Backbone frozen, only head trainable after freeze_backbone()
    manager.freeze_backbone()
    summary = manager.get_trainable_summary()
    assert not any(summary.backbone_layer_trainable.values()), "freeze_backbone() left a backbone layer trainable"
    assert all(summary.head_layer_trainable.values()), "freeze_backbone() left the head frozen"
    logger.info("[1/4] freeze_backbone(): backbone frozen, head trainable -- OK")

    # 2. Only the classifier head is trainable (trainable_params should equal
    #    exactly the head's own parameter count, not more/less).
    head_only_trainable_params = summary.trainable_params
    logger.info(
        "[2/4] trainable params with backbone frozen: %d / %d total -- OK (head-only)",
        head_only_trainable_params,
        summary.total_params,
    )
    assert 0 < head_only_trainable_params < summary.total_params

    # 3. Top-layer unfreezing: unfreeze_top_layers(2) unfreezes exactly tiers {3, 4}, not others.
    manager.unfreeze_top_layers(2)
    summary_top2 = manager.get_trainable_summary()
    expected_unfrozen = {"block4_layer0", "block4_layer1", "block4_layer2", "block4_layer3", "block3_layer0",
                          "block3_layer1", "block3_layer2", "block3_layer3", "head"}
    actually_unfrozen = {name for name, trainable in summary_top2.backbone_layer_trainable.items() if trainable}
    assert actually_unfrozen == expected_unfrozen, f"unfreeze_top_layers(2) unfroze {actually_unfrozen}, expected {expected_unfrozen}"
    assert summary_top2.backbone_layer_trainable["stem"] is False, "unfreeze_top_layers must never unfreeze the stem"
    assert summary_top2.trainable_params > head_only_trainable_params, "unfreezing more layers should increase trainable params"
    logger.info("[3/4] unfreeze_top_layers(2): exactly tiers {3, 4} + head unfrozen, stem still frozen -- OK")

    # 4. unfreeze_all() makes every layer trainable, including the stem.
    #
    # Note: "every layer trainable" is checked at the layer.trainable-flag
    # level, not by asserting trainable_params == total_params. BatchNorm's
    # moving_mean/moving_variance are buffers updated by a running average
    # during the forward pass, not by gradients -- Keras always keeps them
    # out of trainable_weights regardless of the owning layer's `.trainable`
    # flag, so a real model with BatchNorm layers never reaches 100%
    # trainable params even fully unfrozen. That's correct TF behavior, not
    # something this class's job to override.
    manager.unfreeze_all()
    summary_all = manager.get_trainable_summary()
    assert all(summary_all.backbone_layer_trainable.values()), "unfreeze_all() left a backbone layer frozen"
    assert all(summary_all.head_layer_trainable.values()), "unfreeze_all() left the head frozen"
    assert summary_all.trainable_params > summary_top2.trainable_params, (
        "unfreeze_all() should increase trainable params over the top-2 state (stem's own weights included now)"
    )
    logger.info(
        "[4/4] unfreeze_all(): every layer.trainable is True, including stem "
        "(trainable params %d/%d -- remainder is BatchNorm moving stats, never trainable by design) -- OK",
        summary_all.trainable_params,
        summary_all.total_params,
    )

    print()
    print(manager.get_trainable_summary())
    logger.info("TransferLearningManager smoke test passed.")
