import os
import signal
import threading
import time
import shutil
import numpy as np
import tensorflow as tf


# from sources.VAE_seg import  get_network_Gaussian_segmentation



# import os
# import gc
# # import keras
# import time
# from copy import deepcopy
# from keras.preprocessing.image import ImageDataGenerator
# from keras.callbacks import TensorBoard, ModelCheckpoint, LambdaCallback
import matplotlib.pyplot as plt

plt.switch_backend('Agg')


from tensorflow.python.ops import math_ops

from matplotlib.colors import NoNorm

if tf.__version__ < "2.2.0":
    # from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
    print('\x1b[6;30;44m' + 'Currently importing callbacks from TensorFlow version:' + '\x1b[0m', tf.__version__)
else:
    # from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
    print('\x1b[6;30;44m' + 'Currently importing callbacks from TensorFlow version:' + '\x1b[0m', tf.__version__)
#
#
# # import keras
# from tensorflow import keras
# from keras import optimizers, losses
#
#
# import gc
# import warnings
#
#
# from numpy import inf
# from keras  import backend as K
from tensorflow import keras
# from keras import layers
from tensorflow.keras import layers
# from keras.preprocessing.image import  ImageDataGenerator
from scipy.spatial.distance import directed_hausdorff, chebyshev
# import horovod.keras as hvd

# force data format to "channels first"
# keras.backend.set_image_data_format('channels_first')

CEND      = '\33[0m'
CBOLD     = '\33[1m'
CITALIC   = '\33[3m'
CURL      = '\33[4m'
CBLINK    = '\33[5m'
CBLINK2   = '\33[6m'
CSELECTED = '\33[7m'

CBLACK  = '\33[30m'
CRED    = '\33[31m'
CGREEN  = '\33[32m'
CYELLOW = '\33[33m'
CBLUE   = '\33[34m'
CVIOLET = '\33[35m'
CBEIGE  = '\33[36m'
CWHITE  = '\33[37m'

CBLACKBG  = '\33[40m'
CREDBG    = '\33[41m'
CGREENBG  = '\33[42m'
CYELLOWBG = '\33[43m'
CBLUEBG   = '\33[44m'
CVIOLETBG = '\33[45m'
CBEIGEBG  = '\33[46m'
CWHITEBG  = '\33[47m'

CGREY    = '\33[90m'
CRED2    = '\33[91m'
CGREEN2  = '\33[92m'
CYELLOW2 = '\33[93m'
CBLUE2   = '\33[94m'
CVIOLET2 = '\33[95m'
CBEIGE2  = '\33[96m'
CWHITE2  = '\33[97m'

CGREYBG    = '\33[100m'
CREDBG2    = '\33[101m'
CGREENBG2  = '\33[102m'
CYELLOWBG2 = '\33[103m'
CBLUEBG2   = '\33[104m'
CVIOLETBG2 = '\33[105m'
CBEIGEBG2  = '\33[106m'
CWHITEBG2  = '\33[107m'







class KID(keras.metrics.Metric):
    def __init__(self, name, image_size, kid_image_size, **kwargs):
        super().__init__(name=name, **kwargs)

        # KID is estimated per batch and is averaged across batches
        self.kid_tracker = keras.metrics.Mean(name="kid_tracker")
        self.image_size = image_size
        self.kid_image_size = kid_image_size

        # a pretrained InceptionV3 is used without its classification layer
        # transform the pixel values to the 0-255 range, then use the same
        # preprocessing as during pretraining
        self.encoder = keras.Sequential(
            [
                keras.Input(shape=(self.image_size, self.image_size, 3)),
                # layers.Rescaling(255.0),
                # layers.Resizing(height=self.kid_image_size , width=self.kid_image_size),
                tf.keras.layers.experimental.preprocessing.Rescaling(255.0),
                tf.keras.layers.experimental.preprocessing.Resizing(height=self.kid_image_size , width=self.kid_image_size),
                layers.Lambda(keras.applications.inception_v3.preprocess_input),
                keras.applications.InceptionV3(
                    include_top=False,
                    input_shape=(kid_image_size, kid_image_size, 3),
                    weights="imagenet",
                ),
                layers.GlobalAveragePooling2D(),
            ],
            name="inception_encoder",
        )

    def polynomial_kernel(self, features_1, features_2):
        feature_dimensions = tf.cast(tf.shape(features_1)[1], dtype=tf.float32)
        return (features_1 @ tf.transpose(features_2) / feature_dimensions + 1.0) ** 3.0

    def update_state(self, real_images, generated_images, sample_weight=None):
        real_features = self.encoder(real_images, training=False)
        generated_features = self.encoder(generated_images, training=False)

        # compute polynomial kernels using the two sets of features
        kernel_real = self.polynomial_kernel(real_features, real_features)
        kernel_generated = self.polynomial_kernel(
            generated_features, generated_features
        )
        kernel_cross = self.polynomial_kernel(real_features, generated_features)

        # estimate the squared maximum mean discrepancy using the average kernel values
        batch_size = tf.shape(real_features)[0]
        batch_size_f = tf.cast(batch_size, dtype=tf.float32)
        mean_kernel_real = tf.reduce_sum(kernel_real * (1.0 - tf.eye(batch_size))) / (
            batch_size_f * (batch_size_f - 1.0)
        )
        mean_kernel_generated = tf.reduce_sum(
            kernel_generated * (1.0 - tf.eye(batch_size))
        ) / (batch_size_f * (batch_size_f - 1.0))
        mean_kernel_cross = tf.reduce_mean(kernel_cross)
        kid = mean_kernel_real + mean_kernel_generated - 2.0 * mean_kernel_cross

        # update the average KID estimate
        self.kid_tracker.update_state(kid)

    def result(self):
        return self.kid_tracker.result()

    def reset_state(self):
        self.kid_tracker.reset_state()