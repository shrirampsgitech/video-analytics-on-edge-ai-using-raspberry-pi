"""Wraps SequenceDataset in tf.data pipelines for training, validation, and testing.

This is the only module in `training/` allowed to import TensorFlow.
`training/dataset.py` stays NumPy-only and is used here purely through its
`__len__`/`__getitem__` interface, unmodified — this module's job is
composition (shuffling, augmentation, batching, prefetching), not sample
loading.

Loading strategy: rather than `tf.data.Dataset.from_generator` (which runs
the whole Python generator on a single thread with no parallelism), this
builds a `tf.data.Dataset.range(len(dataset))` of plain indices and maps
each index to a sample via `tf.numpy_function`, with `num_parallel_calls`
set so tf.data can call `SequenceDataset.__getitem__` from multiple threads
concurrently. That's the part that actually matters for throughput here:
each sample requires 16 separate image decodes, so parallelizing sample
loading -- not just batching -- is what keeps the GPU fed.
"""

from __future__ import annotations

import logging
from typing import Callable

import numpy as np
import tensorflow as tf

from training.config import TrainingConfig
from training.dataset import SequenceDataset

logger = logging.getLogger(__name__)

# Augmentation magnitudes. Kept as module constants rather than config
# fields for now -- these are cheap to expose via TrainingConfig later if
# they ever need tuning, but adding them prematurely would be config surface
# nothing currently reads.
_BRIGHTNESS_MAX_DELTA = 0.1  # +/- 10% of the [0, 1] pixel range

# (T, H, W, C) clip dtype/label dtype produced by SequenceDataset and
# expected throughout this pipeline.
_CLIP_DTYPE = tf.float32
_LABEL_DTYPE = tf.int32


def _make_load_fn(
    sequence_dataset: SequenceDataset, clip_shape: tuple[int, int, int, int]
) -> Callable[[tf.Tensor], tuple[tf.Tensor, tf.Tensor]]:
    """Builds the per-index sample loader used by `Dataset.map`.

    `SequenceDataset.__getitem__` only performs read-only lookups against
    data built once at construction time (a DataFrame, two dicts) plus a
    Pillow image open/resize -- no shared mutable state -- so it's safe to
    call concurrently from the multiple threads `num_parallel_calls`
    dispatches onto.
    """

    def _load_numpy(index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        clip, label = sequence_dataset[int(index)]
        return clip.astype(np.float32), np.int32(label)

    def _load(index: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        clip, label = tf.numpy_function(func=_load_numpy, inp=[index], Tout=[_CLIP_DTYPE, _LABEL_DTYPE])
        # tf.numpy_function erases static shape info; restore it so batch()
        # and the downstream model see a known shape instead of <unknown>.
        clip.set_shape(clip_shape)
        label.set_shape([])
        return clip, label

    return _load


def _augment_clip(clip: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    """Applies one random flip and one random brightness shift, identical across all frames.

    Augmenting each of the 16 frames independently would inject
    frame-to-frame flicker that looks like noise rather than motion,
    corrupting the exact temporal signal MoViNet is trained to model. So
    exactly one random decision is drawn per clip here and broadcast across
    every frame, never one decision per frame.
    """
    # Horizontal flip: clip is (T, H, W, C); width is axis 2. A single
    # boolean decision is reused for every frame via tf.cond, not per-frame
    # independent flips.
    should_flip = tf.random.uniform((), minval=0.0, maxval=1.0) < 0.5
    clip = tf.cond(should_flip, lambda: tf.reverse(clip, axis=[2]), lambda: clip)

    # Brightness: one shared delta added to every pixel of every frame, then
    # re-clipped to the [0, 1] range SequenceDataset normalizes into.
    brightness_delta = tf.random.uniform((), minval=-_BRIGHTNESS_MAX_DELTA, maxval=_BRIGHTNESS_MAX_DELTA)
    clip = tf.clip_by_value(clip + brightness_delta, 0.0, 1.0)

    return clip, label


def _build_pipeline(
    sequence_dataset: SequenceDataset,
    config: TrainingConfig,
    shuffle: bool,
    augment: bool,
) -> tf.data.Dataset:
    """Shared construction logic behind the three public pipeline builders below."""
    clip_shape = (config.sequence_length, config.frame_height, config.frame_width, config.num_channels)
    load_fn = _make_load_fn(sequence_dataset, clip_shape)

    dataset = tf.data.Dataset.range(len(sequence_dataset))

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=config.shuffle_buffer_size,
            seed=config.random_seed,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(load_fn, num_parallel_calls=tf.data.AUTOTUNE)

    if augment:
        dataset = dataset.map(_augment_clip, num_parallel_calls=tf.data.AUTOTUNE)

    dataset = dataset.batch(config.batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_training_pipeline(sequence_dataset: SequenceDataset, config: TrainingConfig) -> tf.data.Dataset:
    """Train pipeline: shuffled, sequence-consistent augmentation applied, batched, prefetched.

    Args:
        sequence_dataset: A `SequenceDataset` built with `split="train"`.
        config: The run's `TrainingConfig` (supplies batch size, shuffle
            buffer size, seed, and clip shape).

    Returns:
        A `tf.data.Dataset` yielding `(clips, labels)` batches, with
        `clips.shape == (batch_size, sequence_length, height, width, channels)`
        and `labels.shape == (batch_size,)`.
    """
    if sequence_dataset.split != "train":
        raise ValueError(
            f"build_training_pipeline expects a SequenceDataset with split='train', "
            f"got split='{sequence_dataset.split}'"
        )
    return _build_pipeline(sequence_dataset, config, shuffle=True, augment=True)


def build_validation_pipeline(sequence_dataset: SequenceDataset, config: TrainingConfig) -> tf.data.Dataset:
    """Validation pipeline: no shuffling, no augmentation, batched, prefetched.

    Args:
        sequence_dataset: A `SequenceDataset` built with `split="val"`.
        config: The run's `TrainingConfig`.

    Returns:
        A `tf.data.Dataset` yielding deterministic `(clips, labels)` batches.
    """
    if sequence_dataset.split != "val":
        raise ValueError(
            f"build_validation_pipeline expects a SequenceDataset with split='val', "
            f"got split='{sequence_dataset.split}'"
        )
    return _build_pipeline(sequence_dataset, config, shuffle=False, augment=False)


def build_test_pipeline(sequence_dataset: SequenceDataset, config: TrainingConfig) -> tf.data.Dataset:
    """Test pipeline: no shuffling, no augmentation, batched, prefetched.

    Args:
        sequence_dataset: A `SequenceDataset` built with `split="test"`.
        config: The run's `TrainingConfig`.

    Returns:
        A `tf.data.Dataset` yielding deterministic `(clips, labels)` batches.
    """
    if sequence_dataset.split != "test":
        raise ValueError(
            f"build_test_pipeline expects a SequenceDataset with split='test', "
            f"got split='{sequence_dataset.split}'"
        )
    return _build_pipeline(sequence_dataset, config, shuffle=False, augment=False)


if __name__ == "__main__":
    # Smoke test: build all three pipelines against the real manifests and
    # print one batch's shape/dtype/value-range from each, so a shape or
    # normalization regression is obvious without touching model.py.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    smoke_config = TrainingConfig.auto()
    pipeline_builders: dict[str, Callable[[SequenceDataset, TrainingConfig], tf.data.Dataset]] = {
        "train": build_training_pipeline,
        "val": build_validation_pipeline,
        "test": build_test_pipeline,
    }

    for split_name, build_pipeline in pipeline_builders.items():
        split_dataset = SequenceDataset.from_config(smoke_config, split=split_name)
        split_pipeline = build_pipeline(split_dataset, smoke_config)

        clips_batch, labels_batch = next(iter(split_pipeline))
        logger.info(
            "[%s] clips=%s (%s) labels=%s (%s) value_range=[%.3f, %.3f]",
            split_name,
            clips_batch.shape,
            clips_batch.dtype.name,
            labels_batch.shape,
            labels_batch.dtype.name,
            float(tf.reduce_min(clips_batch)),
            float(tf.reduce_max(clips_batch)),
        )
