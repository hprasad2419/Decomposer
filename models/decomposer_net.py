"""Decomposer network for QE/MEC/SPP fractional outputs."""

from __future__ import annotations

from dataclasses import dataclass

import tensorflow as tf


@dataclass
class DecomposerConfig:
    input_dim: int = 6
    hidden_units: int = 128
    hidden_layers: int = 3
    activation: str = "mish"
    output_dim: int = 3


def _resolve_activation(name: str):
    name = name.lower()
    if name == "mish":
        return tf.keras.activations.mish
    if name == "relu":
        return tf.keras.activations.relu
    raise ValueError(f"Unsupported activation '{name}'. Expected 'mish' or 'relu'.")


def build_decomposer(config: DecomposerConfig) -> tf.keras.Model:
    """Build MLP with softmax-constrained channel fractions."""
    activation = _resolve_activation(config.activation)
    inputs = tf.keras.Input(shape=(config.input_dim,), name="kinematic_features")
    x = inputs
    for idx in range(config.hidden_layers):
        x = tf.keras.layers.Dense(
            config.hidden_units,
            activation=activation,
            name=f"hidden_{idx + 1}",
        )(x)
    outputs = tf.keras.layers.Dense(
        config.output_dim,
        activation="softmax",
        name="channel_fractions",
    )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs, name="decomposer_net")


def recover_channel_cross_sections(
    fractions: tf.Tensor, mu_sigma: tf.Tensor
) -> tf.Tensor:
    """Recover channel-wise cross-sections from fractions and inclusive mean."""
    mu_sigma = tf.reshape(mu_sigma, (-1, 1))
    return fractions * mu_sigma
