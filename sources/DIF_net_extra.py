# --------------------------------------------------
#
#     Copyright (C) {2022-2023}
#     Oxford

#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <http://www.gnu.org/licenses/>.
#
#
#
#     {Variational Auto Encoder (VAE) Gaussian}
#     This program comes with ABSOLUTELY NO WARRANTY; for details type `show w'.
#     This is free software, and you are welcome to redistribute it
#     under certain conditions; type `show c' for details.


# from keras.models import Model
#
# from keras.layers import Input, Conv2D, UpSampling2D, LeakyReLU, BatchNormalization, Activation, Lambda,Flatten,Dense,Reshape
# from keras.layers.merge import Concatenate
#
# from keras import backend as K
# from libs.pconv_layer import PConv2D
# from tensorflow.python.ops import math_ops
from tensorflow import keras
# from keras import layers
from tensorflow.keras import layers
import tensorflow as tf
embedding_max_frequency = 1000.0
embedding_dims = 32
import math


def sinusoidal_embedding(x):
    embedding_min_frequency = 1.0
    frequencies = tf.exp(
        tf.linspace(
            tf.math.log(embedding_min_frequency),
            tf.math.log(embedding_max_frequency),
            embedding_dims // 2,
        )
    )
    angular_speeds = 2.0 * math.pi * frequencies
    embeddings = tf.concat(
        [tf.sin(angular_speeds * x), tf.cos(angular_speeds * x)], axis=3
    )
    return embeddings


def ResidualBlock(width):
    def apply(x):
        input_width = x.shape[3]
        if input_width == width:
            residual = x
        else:
            residual = layers.Conv2D(width, kernel_size=1)(x)
        x = layers.BatchNormalization(center=False, scale=False)(x)
        x = layers.Conv2D(
            width, kernel_size=3, padding="same", activation=keras.activations.swish
        )(x)
        x = layers.Conv2D(width, kernel_size=3, padding="same")(x)
        x = layers.Add()([x, residual])
        return x

    return apply



def DownBlock(width, block_depth):
    def apply(x):
        x, skips = x
        for _ in range(block_depth):
            x = ResidualBlock(width)(x)
            skips.append(x)
        x = layers.AveragePooling2D(pool_size=2)(x)
        return x

    return apply


def UpBlock(width, block_depth):
    def apply(x):
        x, skips = x
        x = layers.UpSampling2D(size=2, interpolation="bilinear")(x)
        for _ in range(block_depth):
            x = layers.Concatenate()([x, skips.pop()])
            x = ResidualBlock(width)(x)
        return x

    return apply


def get_network_old(image_size, widths, block_depth):

    noisy_images1 = keras.Input(shape=(image_size, image_size, 3))
    noisy_images2 = keras.Input(shape=(image_size, image_size, 3))


    noise_variances = keras.Input(shape=(1, 1, 1))
    e = layers.Lambda(sinusoidal_embedding)(noise_variances)
    e = layers.UpSampling2D(size=image_size, interpolation="nearest")(e)

    x1 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images1)
    x1 = layers.Concatenate()([x1, e])

    x2 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images2)
    x2 = layers.Concatenate()([x2, e])

    # x = keras.layers.Concatenate(axis=1)([x1, x2])

    skips1 = []
    for width in widths[:-1]:
        x1 = DownBlock(width, block_depth)([x1, skips1])

    for _ in range(block_depth):
        x1 = ResidualBlock(widths[-1])(x1)

    for width in reversed(widths[:-1]):
        x1 = UpBlock(width, block_depth)([x1, skips1])


    skips2 = []
    for width in widths[:-1]:
        x2 = DownBlock(width, block_depth)([x2, skips2])

    for _ in range(block_depth):
        x2 = ResidualBlock(widths[-1])(x2)

    for width in reversed(widths[:-1]):
        x2 = UpBlock(width, block_depth)([x2, skips2])
    # e = layers.(size=image_size, interpolation="nearest")(e)
    # x = layers.MaxPooling2D(pool_size=(1, 1), strides=(1, 1), padding='same')(x)
    # x = layers.AveragePooling2D(pool_size=(2, 1))(x)
    out1 = layers.Conv2D(3, kernel_size=1,  kernel_initializer="zeros", name='outputs_img1')(x1)
    out2 = layers.Conv2D(3, kernel_size=1,  kernel_initializer="zeros", name='outputs_img2')(x2)

    # out1 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img1')(x)
    # out2 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img2')(x)

    return keras.Model([noisy_images1, noisy_images2, noise_variances], [out1, out2], name="residual_unet")


def get_network(image_size, widths, block_depth):

    noisy_images1 = keras.Input(shape=(image_size, image_size, 3))
    noisy_images2 = keras.Input(shape=(image_size, image_size, 3))
    noisy_images3 = keras.Input(shape=(image_size, image_size, 3))
    merged = keras.layers.Concatenate(axis=-1)([noisy_images1, noisy_images2, noisy_images3])


    noise_variances = keras.Input(shape=(1, 1, 1))
    e = layers.Lambda(sinusoidal_embedding)(noise_variances)
    e = layers.UpSampling2D(size=image_size, interpolation="nearest")(e)

    x = layers.Conv2D(widths[0], kernel_size=1)(merged)
    # x1 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images1)
    # x1 = layers.Concatenate()([x1, e])

    # x2 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images2)
    # x2 = layers.Concatenate()([x2, e])

    x = layers.Concatenate()([x, e])

    skips = []
    for width in widths[:-1]:
        x = DownBlock(width, block_depth)([x, skips])

    for _ in range(block_depth):
        x = ResidualBlock(widths[-1])(x)

    for width in reversed(widths[:-1]):
        x = UpBlock(width, block_depth)([x, skips])
    # e = layers.(size=image_size, interpolation="nearest")(e)
    # x = layers.MaxPooling2D(pool_size=(1, 1), strides=(1, 1), padding='same')(x)
    # x = layers.AveragePooling2D(pool_size=(2, 1))(x)
    out = layers.Conv2D(9, kernel_size=1,  kernel_initializer="zeros", name='outputs_img1')(x)
    # out2 = layers.Conv2D(3, kernel_size=1,  kernel_initializer="zeros", name='outputs_img2')(x)

    # out1 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img1')(x)
    # out2 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img2')(x)

    return keras.Model([noisy_images1, noisy_images2, noisy_images3, noise_variances], out, name="residual_unet")



def get_network_extra(image_size, widths, block_depth):

    noisy_images1 = keras.Input(shape=(image_size, image_size, 3))
    noisy_images2 = keras.Input(shape=(image_size, image_size, 3))
    noisy_images3 = keras.Input(shape=(image_size, image_size, 3))
    merged = keras.layers.Concatenate(axis=-1)([noisy_images1, noisy_images2])


    noise_variances = keras.Input(shape=(1, 1, 1))
    e = layers.Lambda(sinusoidal_embedding)(noise_variances)
    e = layers.UpSampling2D(size=image_size, interpolation="nearest")(e)

    x = layers.Conv2D(widths[0], kernel_size=1)(merged)
    # x1 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images1)
    # x1 = layers.Concatenate()([x1, e])

    # x2 = layers.Conv2D(widths[0], kernel_size=1)(noisy_images2)
    # x2 = layers.Concatenate()([x2, e])

    x = layers.Concatenate()([x, e])

    skips = []
    for width in widths[:-1]:
        x = DownBlock(width, block_depth)([x, skips])

    for _ in range(block_depth):
        x = ResidualBlock(widths[-1])(x)

    for width in reversed(widths[:-1]):
        x = UpBlock(width, block_depth)([x, skips])
    # e = layers.(size=image_size, interpolation="nearest")(e)
    # x = layers.MaxPooling2D(pool_size=(1, 1), strides=(1, 1), padding='same')(x)
    # x = layers.AveragePooling2D(pool_size=(2, 1))(x)
    out = layers.Conv2D(6, kernel_size=1,  kernel_initializer="zeros", name='outputs_img1')(x)
    # out2 = layers.Conv2D(3, kernel_size=1,  kernel_initializer="zeros", name='outputs_img2')(x)

    # out1 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img1')(x)
    # out2 = layers.Conv2DTranspose(3, kernel_size=1, strides=2, kernel_initializer="zeros", name='outputs_img2')(x)

    return keras.Model([noisy_images1, noisy_images2, noisy_images3, noise_variances], out, name="residual_unet")




