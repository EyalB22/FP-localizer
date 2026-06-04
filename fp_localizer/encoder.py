"""
MLP encoder g: vector in R^d_in -> L2-normalized embedding in R^d_emb.

Parameterized so changing architecture is one call-site edit in train.py.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_encoder(d_in,
                  d_emb=32,
                  hidden=(128, 128, 64),
                  activation='gelu',
                  l2_normalize=True,
                  name='encoder'):
    inp = keras.Input(shape=(d_in,), name='vector')
    x = inp
    for i, units in enumerate(hidden):
        x = layers.Dense(units, activation=activation, name=f'hidden_{i}')(x)
    x = layers.Dense(d_emb, name='embedding')(x)
    if l2_normalize:
        x = layers.Lambda(
            lambda t: tf.math.l2_normalize(t, axis=-1),
            name='l2_normalize')(x)
    return keras.Model(inp, x, name=name)
