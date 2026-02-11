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

import os
import signal
import threading
import time
import shutil
import numpy as np
import tensorflow as tf


# from sources.VAE_seg import  get_network_Gaussian_segmentation

from .DIF_preprocess_data_extra import preprocess_run, preprocess_run_inf

import os
# import gc
# import keras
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


# import keras
# from keras import optimizers, losses
from tensorflow.keras import optimizers, losses

import gc
import warnings


from numpy import inf
# from keras  import backend as K
from tensorflow.keras import  backend as K
from tensorflow import keras
# from keras import layers
from tensorflow.keras import layers
from sources.DIF_net_extra import get_network_extra
from sources import metrics
# from keras.preprocessing.image import  ImageDataGenerator
from scipy.spatial.distance import directed_hausdorff, chebyshev
# import horovod.keras as hvd

# force data format to "channels first"
# keras.backend.set_image_data_format('channels_first')
# from tensorflow.data.experimental import DistributeOptions, AutoShardPolicy
# from  import options as options_lib
# import tensorflow.data.Options as options_lib

# tf.data.experimental.options.experimental_distribute.auto_shard_policy = tf.data.experimental.create_option(
#     name="auto_shard_policy",
#     ty=tf.data.experimental.DistributeOptions.AutoShardPolicy,
#     docstring="The type of sharding to use. See "
#     "`tf.data.experimental.AutoShardPolicy` for additional information.",
#     default_factory=lambda: tf.data.experimental.DistributeOptions.AutoShardPolicy.DATA,
# )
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

checkpoint_path = "checkpoints_extra/diffusion_model"

class GarbageCollectionCallback(tf.keras.callbacks.Callback):
    """Save the model after every epoch.

    `filepath` can contain named formatting settings,
    which will be filled with the values of `epoch` and
    keys in `logs` (passed in `on_epoch_end`).

    For example: if `filepath` is `weights.{epoch:02d}-{val_loss:.2f}.hdf5`,
    then the model checkpoints will be saved with the epoch number and
    the validation loss in the filename.

    # Arguments
        filepath: string, path to save the model file.
        monitor: quantity to monitor.
        verbose: verbosity mode, 0 or 1.
        save_best_only: if `save_best_only=True`,
            the latest best model according to
            the quantity monitored will not be overwritten.
        save_weights_only: if True, then only the model's weights will be
            saved (`model.save_weights(filepath)`), else the full model
            is saved (`model.save(filepath)`).
        mode: one of {auto, min, max}.
            If `save_best_only=True`, the decision
            to overwrite the current save file is made
            based on either the maximization or the
            minimization of the monitored quantity. For `val_acc`,
            this should be `max`, for `val_loss` this should
            be `min`, etc. In `auto` mode, the direction is
            automatically inferred from the name of the monitored quantity.
        period: Interval (number of epochs) between checkpoints.
    """
    #
    # def __init__(self, filepath, monitor='val_loss', verbose=0,
    #              save_best_only=False, save_weights_only=False,
    #              mode='auto', period=1):
    #     super(ModelCheckpoint, self).__init__()
    #     self.monitor = monitor
    #     self.verbose = verbose
    #     self.filepath = filepath
    #     self.save_best_only = save_best_only
    #     self.save_weights_only = save_weights_only
    #     self.period = period
    #     self.epochs_since_last_save = 0
    #
    #     if mode not in ['auto', 'min', 'max']:
    #         warnings.warn('ModelCheckpoint mode %s is unknown, '
    #                       'fallback to auto mode.' % (mode),
    #                       RuntimeWarning)
    #         mode = 'auto'
    #
    #     if mode == 'min':
    #         self.monitor_op = np.less
    #         self.best = np.Inf
    #     elif mode == 'max':
    #         self.monitor_op = np.greater
    #         self.best = -np.Inf
    #     else:
    #         if 'acc' in self.monitor or self.monitor.startswith('fmeasure'):
    #             self.monitor_op = np.greater
    #             self.best = -np.Inf
    #         else:
    #             self.monitor_op = np.less
    #             self.best = np.Inf

    def on_epoch_end(self, epoch, logs=None):
        # logs = logs or {}
        # self.epochs_since_last_save += 1
        # if self.epochs_since_last_save >= self.period:
        #     self.epochs_since_last_save = 0
        #     filepath = self.filepath.format(epoch=epoch + 1, **logs)
        #     if self.save_best_only:
        #         current = logs.get(self.monitor)
        #         if current is None:
        #             warnings.warn('Can save best model only with %s available, '
        #                           'skipping.' % (self.monitor), RuntimeWarning)
        #         else:
        #             if self.monitor_op(current, self.best):
        #                 if self.verbose > 0:
        #                     print('\nEpoch %05d: %s improved from %0.5f to %0.5f,'
        #                           ' saving model to %s'
        #                           % (epoch + 1, self.monitor, self.best,
        #                              current, filepath))
        #                 self.best = current
        #                 if self.save_weights_only:
        #                     self.model.save_weights(filepath, overwrite=True)
        #                 else:
        #                     self.model.save(filepath, overwrite=True)
        #             else:
        #                 if self.verbose > 0:
        #                     print('\nEpoch %05d: %s did not improve from %0.5f' %
        #                           (epoch + 1, self.monitor, self.best))
        #     else:
        #         if self.verbose > 0:
        #             print('\nEpoch %05d: saving model to %s' % (epoch + 1, filepath))
        #         if self.save_weights_only:
        #             self.model.save_weights(filepath, overwrite=True)
        #         else:
        #             self.model.save(filepath, overwrite=True)
        print(CYELLOW +'Full garbage collection:'+ CEND, 'epoch {}'.format(epoch + 1))
        gc.collect()
        print(gc.get_stats())





class threadsafe_iter:
    """Takes an iterator/generator and makes it thread-safe by
    serializing call to the `next` method of given iterator/generator.
    """
    def __init__(self, it):
        self.it = it
        self.lock = threading.Lock()

    def __iter__(self):
        return self

    def __next__(self):
        with self.lock:
            return self.it.__next__()


def threadsafe_generator(f):
    """A decorator that takes a generator function and makes it thread-safe.
    """
    def g(*a, **kw):
        return threadsafe_iter(f(*a, **kw))
    return g


class BuildDiffusionModel(keras.Model):
    def __init__(self, image_size, widths, block_depth, max_signal_rate, min_signal_rate,
                 kid_image_size, batch_size, kid_diffusion_steps, plot_diffusion_steps, ema):
        super().__init__()

        # self.normalizer = layers.Normalization(axis=None)
        self.normalizer = tf.keras.layers.experimental.preprocessing.Normalization(axis=None)
        # self.normalizer_mean = tf.keras.layers.experimental.preprocessing.Normalization(axis=None).mean()
        # self.normalizer_var = tf.keras.layers.experimental.preprocessing.Normalization(axis=None).variance()
        self.max_signal_rate = max_signal_rate
        self.min_signal_rate = min_signal_rate
        self.kid_image_size = kid_image_size
        self.image_size = image_size
        self.batch_size = batch_size
        self.kid_diffusion_steps = kid_diffusion_steps
        self.plot_diffusion_steps =plot_diffusion_steps
        self.ema = ema
        self.widths = widths
        self.block_depth = block_depth
        self.network = get_network_extra(self.image_size, self.widths, self.block_depth)
        self.network.summary()
        self.ema_network = keras.models.clone_model(self.network)


    def call(self, x):

        x = self.network
        return x


    def compile(self, **kwargs):
        super().compile(**kwargs)
        self.noise_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.noise_loss_tracker1 = keras.metrics.Mean(name="noise_loss1")
        self.image_loss_tracker1 = keras.metrics.Mean(name="image_loss1")
        self.noise_loss_tracker2 = keras.metrics.Mean(name="noise_loss2")
        self.image_loss_tracker2 = keras.metrics.Mean(name="image_loss2")
        self.noise_loss_tracker3 = keras.metrics.Mean(name="noise_loss3")
        self.image_loss_tracker3 = keras.metrics.Mean(name="image_loss3")

        self.kid1 = metrics.KID(name="kId1", image_size=self.image_size,  kid_image_size=self. kid_image_size)
        # self.kid2 = metrics.KID(name="kId2", image_size=self.image_size,  kid_image_size=self. kid_image_size)
        # self.kid3 = metrics.KID(name="kId3", image_size=self.image_size,  kid_image_size=self. kid_image_size)
        # self.noise_loss_tracker.update_state(total_loss)
        # self.noise_loss_tracker1.update_state(noise_loss1)
        # self.image_loss_tracker1.update_state(image_loss1)

    @property
    def metrics(self):
        # return [self.noise_loss_tracker, self.noise_loss_tracker1, self.noise_loss_tracker2, self.noise_loss_tracker3,
        #         self.image_loss_tracker1, self.image_loss_tracker2, self.image_loss_tracker3,
        #         self.kid1, self.kid2, self.kid3]

        return [self.noise_loss_tracker, self.noise_loss_tracker1, self.image_loss_tracker1, self.kid1]

    def denormalize(self, im1, im2):
        # im1, im2 = images
        # convert the pixel values back to 0-1 range

        mn = self.normalizer.mean
        mv = self.normalizer.variance

        images1 = mn + im1 * mv**0.5
        images2 = mn + im2 * mv ** 0.5

        return tf.clip_by_value(images1, 0.0, 1.0), tf.clip_by_value(images2, 0.0, 1.0)

    def denormalize_test(self, im1, im2):
        mn = self.normalizer.mean
        mv = self.normalizer.variance

        images1 = mn + im1 * mv**0.5
        images2 = mn + im2 * mv ** 0.5

        return tf.clip_by_value(images1, 0.0, 1.0), tf.clip_by_value(images2, 0.0, 1.0)

    def diffusion_schedule(self, diffusion_times):
        # diffusion times -> angles
        start_angle = tf.acos(self.max_signal_rate)
        end_angle = tf.acos(self.min_signal_rate)

        diffusion_angles = start_angle + diffusion_times * (end_angle - start_angle)

        # angles -> signal and noise rates
        signal_rates = tf.cos(diffusion_angles)
        noise_rates = tf.sin(diffusion_angles)
        # note that their squared sum is always: sin^2(x) + cos^2(x) = 1

        return noise_rates, signal_rates

    # def denoise(self, noisy_images1, noisy_images2, noise_rates1, signal_rates1, noise_rates2, signal_rates2, training):
    #     # the exponential moving average weights are used at evaluation
    #     if training:
    #         network = self.network
    #
    #     else:
    #         network = self.ema_network
    #
    #     # predict noise component and calculate the image component using it
    #     # print("noisy_images1", noisy_images1)
    #     # print("noisy_images2", noisy_images2)
    #     # pred_noises1, pred_noises2 = network([noisy_images1, noisy_images2, (noise_rates1 + noise_rates2)**2], training=training)
    #     pred_noises = network([noisy_images1, noisy_images2, (noise_rates1 + noise_rates2) ** 2],
    #                                          training=training)
    #     pred_noises1 = pred_noises[:,:,:,:3]
    #     pred_noises2 = pred_noises[:,:,:,3:]
    #     # print("pred_noises1", pred_noises1)
    #     # print("pred_noises2", pred_noises2)
    #     pred_images1 = (noisy_images1 - noise_rates1 * pred_noises1) / signal_rates1
    #     pred_images2 = (noisy_images2 - noise_rates2 * pred_noises2) / signal_rates2
    #     return pred_noises1, pred_noises2, pred_images1, pred_images2

    def denoise(self, noisy_images1, noisy_images2, noisy_images3, noise_rates1, signal_rates1, training):
        # the exponential moving average weights are used at evaluation
        if training:
            network = self.network

        else:
            network = self.ema_network

        # predict noise component and calculate the image component using it
        # print("noisy_images1", noisy_images1)
        # print("noisy_images2", noisy_images2)
        # pred_noises1, pred_noises2 = network([noisy_images1, noisy_images2, (noise_rates1 + noise_rates2)**2], training=training)
        pred_noises = network([noisy_images1, noisy_images2, noisy_images3, noise_rates1 ** 2],
                              training=training)
        pred_noises1 = pred_noises[:, :, :, :3]
        pred_noises2 = pred_noises[:, :, :, 3:6]
        # pred_noises3 = pred_noises[:, :, :, 6:]
        # print("pred_noises1", pred_noises1)
        # print("pred_noises2", pred_noises2)
        pred_images1 = (noisy_images1 - noise_rates1 * pred_noises1) / signal_rates1
        pred_images2 = (noisy_images2 - noise_rates1 * pred_noises2) / signal_rates1
        # pred_images3 = (noisy_images3 - noise_rates1 * pred_noises3) / signal_rates1
        return pred_noises, pred_noises1, pred_noises2,  pred_images1, pred_images2
    def reverse_diffusion(self, initial_noise, diffusion_steps):
        # reverse diffusion = sampling
        num_images = initial_noise.shape[0]
        step_size = 1.0 / diffusion_steps

        # important line:
        # at the first sampling step, the "noisy image" is pure noise
        # but its signal rate is assumed to be nonzero (min_signal_rate)
        next_noisy_images1 = initial_noise[:,:,:,:3]
        next_noisy_images2 = initial_noise[:,:,:,3:6]
        next_noisy_images3 = initial_noise[:, :, :, 6:]
        # next_noisy_images2 = initial_noise

        # z = tf.math.equal(next_noisy_images1, next_noisy_images2)
        #
        # if np.array(z).any() is False:
        #     print("next_noisy_images1 != next_noisy_images2")

        for step in range(diffusion_steps):
            noisy_images1 = next_noisy_images1
            noisy_images2 = next_noisy_images2
            noisy_images3 = next_noisy_images3
            # separate the current noisy image to its components
            diffusion_times = tf.ones((num_images, 1, 1, 1)) - step * step_size
            noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
            # return pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2
            pred_noises,  pred_noises1, pred_noises2, pred_images1, pred_images2 = self.denoise(
                noisy_images1, noisy_images2, noisy_images3, noise_rates, signal_rates, training=False
            )
            # pred_noises1, pred_images1, pred_images2 = self.denoise(
            #     noisy_images1, noisy_images2, noise_rates, signal_rates, training=True
            # )
            # network used in eval mode

            # remix the predicted components using the next signal and noise rates
            next_diffusion_times = diffusion_times - step_size
            next_noise_rates, next_signal_rates = self.diffusion_schedule(
                next_diffusion_times
            )
            next_noisy_images1 = (
                next_signal_rates * pred_images1 + next_noise_rates * pred_noises1
            )
            next_noisy_images2 = (
                    next_signal_rates * pred_images2 + next_noise_rates * pred_noises2
            )
            # next_noisy_images3 = (
            #         next_signal_rates * pred_images3 + next_noise_rates * pred_noises3
            # )
            # this new noisy image will be used in the next step

        return pred_images1, pred_images2

    def generate(self, num_images, diffusion_steps):
        # noise -> images -> denormalized images
        initial_noise = tf.random.normal(shape=(num_images, self.image_size, self.image_size, 9))
        generated_images1, generated_images2 = self.reverse_diffusion(initial_noise, diffusion_steps)
        generated_images1, generated_images2 = self.denormalize(generated_images1, generated_images2)
        return generated_images1, generated_images2



    def train_step(self, images):
        im1, im2, im3 = images
        # print("images", images[0])
        images1 = self.normalizer(im1, training=True)
        images2 = self.normalizer(im2, training=True)
        images3 = self.normalizer(im3, training=True)
        # print("images", images)
        noises = tf.random.normal(shape=(self.batch_size, self.image_size, self.image_size, 6))
        n1 = noises[:,:,:,:3]
        n2 = noises[:,:,:,3:6]

        # z = tf.math.equal(n1, n2)
        # # if np.array(z).any() is False:
        # #     print("n1 != n2")
        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=(self.batch_size, 1, 1, 1), minval=0.0, maxval=1.0
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
        # mix the images with noises accordingly
        # print("signal_rates", signal_rates)
        sr1 = sr2 = sr3 = signal_rates
        nr1 = nr2 = nr3 = noise_rates

        # print("noise_rates", noise_rates)
        # print("noises", noises)
        noisy_images1 = sr1 * images1 + nr1 * n1
        noisy_images2 = images2
        noisy_images3 = sr3 * images3 + nr3 * n2

        # print("noisy_images1", noisy_images1)
        # print("noisy_images2", noisy_images2)

        with tf.GradientTape() as tape:
            # train the network to separate noisy images to their components
            pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2 = self.denoise(
                noisy_images1, noisy_images2, noisy_images3, noise_rates, signal_rates, training=True
            )
            # pred_noises2, pred_images2 = self.denoise(
            #     noisy_images2, noise_rates, signal_rates, training=True
            # )

            noise_loss1 = self.loss(n1, pred_noises1)  # used for training

            image_loss1 = self.loss(images1, pred_images1)  # only used as metric
            image_loss2 = self.loss(images2, pred_images2)  # only used as metric
            total_loss = noise_loss1 + image_loss1 + image_loss2
            # total_loss = noise_loss1 + image_loss2

        gradients = tape.gradient(total_loss, self.network.trainable_weights)
        # gradients = tape.gradient([noise_loss1, noise_loss2], self.network.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.network.trainable_weights))

        self.noise_loss_tracker.update_state(total_loss)
        self.noise_loss_tracker1.update_state(noise_loss1)
        self.image_loss_tracker1.update_state(image_loss1)


        # track the exponential moving averages of weights
        for weight, ema_weight in zip(self.network.weights, self.ema_network.weights):
            ema_weight.assign(self.ema * ema_weight + (1 - self.ema) * weight)

        # KID is not measured during the training phase for computational efficiency
        return {m.name: m.result() for m in self.metrics[:-1]}

    def test_step(self, imagesx):
        # images = images[0]
        # normalize images to have standard deviation of 1, like the noises
        imx1, imx2, imx3 = imagesx
        im1 = self.normalizer(imx1, training=False)
        im2 = self.normalizer(imx2, training=False)
        im3 = self.normalizer(imx3, training=False)
        noises = tf.random.normal(shape=(self.batch_size, self.image_size, self.image_size, 6))
        n1 = noises[:, :, :, :3]
        n2 = noises[:, :, :, 3:6]

        # z = tf.math.equal(n1, n2)
        # if np.array(z).any() is False:
        #     print("n1 != n2")
        # sample uniform random diffusion times
        diffusion_times = tf.random.uniform(
            shape=(self.batch_size, 1, 1, 1), minval=0.0, maxval=1.0
        )
        noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)

        sr1 = sr2 = sr3 = signal_rates
        nr1 = nr2 = nr3 = noise_rates

        # print("noise_rates", noise_rates)
        # print("noises", noises)
        noisy_images1 = sr1 * im1 + nr1 * n1
        noisy_images2 = im2
        noisy_images3 = sr3 * im3 + nr3 * n2

        # mix the images with noises accordingly
        # noisy_images = signal_rates * images + noise_rates * noises
        # noisy_images1 = signal_rates * im1 + noise_rates * n1
        # noisy_images2 = signal_rates * im2 + noise_rates * n2

        # use the network to separate noisy images to their components
        # pred_noises, pred_images = self.denoise(
        #     noisy_images, noise_rates, signal_rates, training=False
        # )
        pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2 = self.denoise(
          noisy_images1, noisy_images2, noisy_images3, noise_rates, signal_rates, training=True
        )
        # total_loss = self.loss(n2, pred_noises)

        image_loss1 = self.loss(im1, pred_images1)
        image_loss2 = self.loss(im2, pred_images2)
        noise_loss1 = self.loss(n1, pred_noises1)
        total_loss = noise_loss1 + image_loss1 + image_loss2
        # self.noise_loss_tracker.update_state(total_loss)
        # self.image_loss_tracker1.update_state(image_loss1)

        self.noise_loss_tracker.update_state(total_loss)
        self.noise_loss_tracker1.update_state(noise_loss1)
        self.image_loss_tracker1.update_state(image_loss1)


        # measure KID between real and generated images
        # this is computationally demanding, kid_diffusion_steps has to be small
        images1, images2 = self.denormalize(im1, im2)
        # images2 = self.denormalize(im2)
        generated_images1,  generated_images2 = self.generate(
            num_images=self.batch_size, diffusion_steps=self.kid_diffusion_steps
        )
        self.kid1.update_state(images1, generated_images1)


        # self.kid2.update_state()
        return {m.name: m.result() for m in self.metrics}

    def plot_images(self, epoch=None, logs=None, num_rows=3, num_cols=6):
        # plot random generated images for visual evaluation of generation quality
        generated_images1, generated_images2 = self.generate(
            num_images=num_rows * num_cols,
            diffusion_steps=self.plot_diffusion_steps,
        )

        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                plt.imshow(generated_images1[index])
                plt.axis("off")
        plt.tight_layout()
        plt.savefig(Image_save.format("1", epoch))
        plt.cla()
        plt.close()
        plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
        for row in range(num_rows):
            for col in range(num_cols):
                index = row * num_cols + col
                plt.subplot(num_rows, num_cols, index + 1)
                plt.imshow(generated_images2[index])
                plt.axis("off")
        plt.tight_layout()
        plt.savefig(Image_save.format("2", epoch))
        plt.cla()
        plt.close()
        # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
        # for row in range(num_rows):
        #     for col in range(num_cols):
        #         index = row * num_cols + col
        #         plt.subplot(num_rows, num_cols, index + 1)
        #         plt.imshow(generated_images3[index])
        #         plt.axis("off")
        # plt.tight_layout()
        # plt.savefig(Image_save.format("3", epoch))
        # plt.cla()
        # plt.close()
    def plot_images_xyz(self,   epoch=None, logs=None, num_rows=None, num_cols=None, THIS_PATH=None, settings=None):
            # plot random generated images for visual evaluation of generation quality
            # Image_save = THIS_PATH + '/prediction_image_diffusion_outputs/img_{}_{}.png'

            Image_savex = THIS_PATH + '/sources/diffusion_temporary_image_outputs_extra/BOP/img_gt_bin_rnd_{}_epoch_{}.png'
            Image_savey = THIS_PATH + '/prediction_image_diffusion_outputs_extra/img_gt_bin_rnd_{}.png'
            # print('Image_save', Image_save)
            # generated_images1, generated_images2, generated_images3 = self.generate_test(
            #     num_images=num_rows * num_cols,
            #     diffusion_steps=self.plot_diffusion_steps,
            # )
            # generated_images1, generated_images2, generated_images3 = self.reverse_diffusion(initial_noise,
            #
            # num_rows = 2
            # num_cols = int(np.array(img).shape[0] / num_rows)
            xtran2, xtran3 = preprocess_run(settings)
            # img1 = np.array(xtran1).squeeze(axis=1)
            img2 = np.array(xtran2).squeeze(axis=1)
            img3 = np.array(xtran3).squeeze(axis=1)
            # print('xtran1', img.shape)
            # num_rows = 2
            # num_cols = 3

            num_rows = 2
            # num_cols = int(np.array(img1).shape[0] / num_rows)
            num_cols = 3

            num_images = num_rows * num_cols
            initial_noise = tf.random.normal(shape=(num_images, self.image_size, self.image_size, 9))
            # print('initial_noise[:, :, :, :3]', np.array(initial_noise[:, :, :, :3]).shape)


            diffusion_steps = self.plot_diffusion_steps

            step_size = 1.0 / diffusion_steps

            # important line:
            # at the first sampling step, the "noisy image" is pure noise
            # but its signal rate is assumed to be nonzero (min_signal_rate)
            # img = np.array(img)
            # next_noisy_images1 = img[3, :, :, :]
            # next_noisy_images2 = img[3, :, :, :]
            # next_noisy_images3 = img[3, :, :, :]
            next_noisy_images1 = initial_noise[:, :, :, :3]
            # next_noisy_images2 = initial_noise[:, :, :, 3:6]
            next_noisy_images2 = img2[:, :, :, :]
            next_noisy_images3 = img3[:, :, :, :]
            # next_noisy_images3 = initial_noise[:, :, :, 6:]
            # img = np.array(img).squeeze(axis=1)
            # next_noisy_images1 = img[:, :, :, :]
            # # print('img[:, 0, :, :, :]', np.array(img[:, :, :, :]).shape)
            #
            #
            # next_noisy_images2 = img[:, :, :, :]
            # next_noisy_images3 = img[:, :, :, :]

            # next_noisy_images2 = initial_noise

            # z = tf.math.equal(next_noisy_images1, next_noisy_images2)
            #
            # if np.array(z).any() is False:
            #     print("next_noisy_images1 != next_noisy_images2")

            for step in range(diffusion_steps):
                noisy_images1 = next_noisy_images1
                noisy_images2 = next_noisy_images2
                noisy_images3 = next_noisy_images3
                # separate the current noisy image to its components
                diffusion_times = tf.ones((num_images, 1, 1, 1)) - step * step_size
                noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
                # return pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2
                pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2= self.denoise(
                    noisy_images1, noisy_images2, noisy_images3, noise_rates, signal_rates, training=False
                )
                # pred_noises1, pred_images1, pred_images2 = self.denoise(
                #     noisy_images1, noisy_images2, noise_rates, signal_rates, training=True
                # )
                # network used in eval mode

                # remix the predicted components using the next signal and noise rates
                next_diffusion_times = diffusion_times - step_size
                next_noise_rates, next_signal_rates = self.diffusion_schedule(
                    next_diffusion_times
                )
                next_noisy_images1 = (
                        next_signal_rates * pred_images1 + next_noise_rates * pred_noises1
                )
                next_noisy_images2 = (
                        next_signal_rates * pred_images2 + next_noise_rates * pred_noises2
                )
                # next_noisy_images3 = (
                #         next_signal_rates * pred_images3 + next_noise_rates * pred_noises3
                # )

            generated_images1, generated_images2 = self.denormalize(pred_images1,pred_images2)


            plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            for row in range(num_rows):
                for col in range(num_cols):
                    index = row * num_cols + col
                    plt.subplot(num_rows, num_cols, index + 1)
                    plt.imshow(generated_images1[index])
                    plt.axis("off")
            plt.tight_layout()
            plt.savefig(Image_save.format("1", epoch))
            plt.cla()
            plt.close()
            plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            for row in range(num_rows):
                for col in range(num_cols):
                    index = row * num_cols + col
                    plt.subplot(num_rows, num_cols, index + 1)
                    plt.imshow(img2[index])
                    plt.axis("off")
            plt.tight_layout()
            plt.savefig(Image_save.format("each", "provided_binary_input"))
            plt.cla()
            plt.close()
            plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            for row in range(num_rows):
                for col in range(num_cols):
                    index = row * num_cols + col
                    plt.subplot(num_rows, num_cols, index + 1)
                    plt.imshow(img3[index])
                    plt.axis("off")
            plt.tight_layout()
            plt.savefig(Image_save.format("each", "provided_random_input"))
            plt.cla()
            plt.close()


            # for i in range(num_images):
            #     # _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
            #     _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
            #     axes[0].imshow(img2[i, :, :, :])
            #     axes[0].set_title('Binary Label', fontsize=10)
            #     axes[1].imshow(img1[i, :, :, :])
            #     axes[1].set_title('Original Image', fontsize=10)
            #     axes[2].imshow(generated_images1[i, :, :, :])
            #     axes[2].set_title('DIF Predicted Image', fontsize=10)
            #     plt.tight_layout()
            #     # plt.savefig(Image_savex.format(i, epoch + 1), dpi=1200)
            #     plt.rcParams['figure.dpi'] = 300
            #     plt.rcParams['savefig.dpi'] = 300
            #     plt.savefig(Image_savex.format(i, epoch + 1))
            #     plt.cla()
            #     plt.close()
            #
            # for i in range(num_images):
            #     # _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
            #     _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
            #     axes[0].imshow(img2[i, :, :, :])
            #     axes[0].set_title('Binary Label', fontsize=10)
            #     axes[1].imshow(img1[i, :, :, :])
            #     axes[1].set_title('Original Image', fontsize=10)
            #     axes[2].imshow(generated_images1[i, :, :, :])
            #     axes[2].set_title('DIF Predicted Image', fontsize=10)
            #     plt.tight_layout()
            #     # plt.savefig(Image_savex.format(i, epoch + 1), dpi=1200)
            #     plt.rcParams['figure.dpi'] = 300
            #     plt.rcParams['savefig.dpi'] = 300
            #     plt.savefig(Image_savey.format(i))
            #     plt.cla()
            #     plt.close()


            for i in range(num_images):
                # _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                axes[0].imshow(img2[i, :, :, :])
                axes[0].set_title('Binary Label', fontsize=10)
                axes[1].imshow(img3[i, :, :, :])
                axes[1].set_title('Target Image', fontsize=10)
                axes[2].imshow(generated_images1[i, :, :, :])
                axes[2].set_title('DIF Predicted Image', fontsize=10)
                plt.tight_layout()
                # plt.savefig(Image_savex.format(i, epoch + 1), dpi=1200)
                plt.rcParams['figure.dpi'] = 300
                plt.rcParams['savefig.dpi'] = 300
                plt.savefig(Image_savex.format(i, epoch + 1))
                plt.cla()
                plt.close()

            num_imagesx = int(np.array(img2).shape[0])
            for i in range(num_imagesx):
                # _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                axes[0].imshow(img2[i, :, :, :])
                axes[0].set_title('Binary Label', fontsize=10)
                axes[1].imshow(img3[i, :, :, :])
                axes[1].set_title('Target Image', fontsize=10)
                axes[2].imshow(generated_images1[i, :, :, :])
                axes[2].set_title('DIF Predicted Image', fontsize=10)
                plt.tight_layout()
                # plt.savefig(Image_savex.format(i, epoch + 1), dpi=1200)
                plt.rcParams['figure.dpi'] = 300
                plt.rcParams['savefig.dpi'] = 300
                plt.savefig(Image_savey.format(i))
                plt.cla()
                plt.close()

    def plot_images_xyz_test(self,   epoch=None, logs=None, num_rows=None, num_cols=None, THIS_PATH=None, settings=None):
            # plot random generated images for visual evaluation of generation quality
            # Image_save = THIS_PATH + '/prediction_image_diffusion_outputs/img_{}_{}.png'

            Image_savex = THIS_PATH + '/prediction_image_diffusion_outputs_extra/img_gt_bin_rnd_{}.png'
            # print('Image_save', Image_save)
            # generated_images1, generated_images2, generated_images3 = self.generate_test(
            #     num_images=num_rows * num_cols,
            #     diffusion_steps=self.plot_diffusion_steps,
            # )
            # generated_images1, generated_images2, generated_images3 = self.reverse_diffusion(initial_noise,
            #
            # num_rows = 2
            # num_cols = int(np.array(img).shape[0] / num_rows)
            xtran2, xtran3 = preprocess_run_inf(settings)
            # xtran1, xtran2, xtran3 = preprocess_run(settings)
            # img1 = np.array(xtran1).squeeze(axis=1)
            img2 = np.array(xtran2).squeeze(axis=1)
            img3 = np.array(xtran3).squeeze(axis=1)
            # print('xtran1', img.shape)
            # num_rows = 2
            # num_cols = 3

            num_rows = 2
            num_cols = int(np.array(img2).shape[0])

            num_images = num_rows * num_cols
            initial_noise = tf.random.normal(shape=(num_images, self.image_size, self.image_size, 9))
            # print('initial_noise[:, :, :, :3]', np.array(initial_noise[:, :, :, :3]).shape)


            diffusion_steps = self.plot_diffusion_steps

            step_size = 1.0 / diffusion_steps

            # important line:
            # at the first sampling step, the "noisy image" is pure noise
            # but its signal rate is assumed to be nonzero (min_signal_rate)
            # img = np.array(img)
            # next_noisy_images1 = img[3, :, :, :]
            # next_noisy_images2 = img[3, :, :, :]
            # next_noisy_images3 = img[3, :, :, :]
            next_noisy_images1 = initial_noise[:, :, :, :3]
            # next_noisy_images2 = initial_noise[:, :, :, 3:6]
            next_noisy_images2 = img2[:, :, :, :]
            next_noisy_images3 = img3[:, :, :, :]
            # next_noisy_images3 = initial_noise[:, :, :, 6:]
            # img = np.array(img).squeeze(axis=1)
            # next_noisy_images1 = img[:, :, :, :]
            # # print('img[:, 0, :, :, :]', np.array(img[:, :, :, :]).shape)
            #
            #
            # next_noisy_images2 = img[:, :, :, :]
            # next_noisy_images3 = img[:, :, :, :]

            # next_noisy_images2 = initial_noise

            # z = tf.math.equal(next_noisy_images1, next_noisy_images2)
            #
            # if np.array(z).any() is False:
            #     print("next_noisy_images1 != next_noisy_images2")

            for step in range(diffusion_steps):
                noisy_images1 = next_noisy_images1
                noisy_images2 = next_noisy_images2
                noisy_images3 = next_noisy_images3
                # separate the current noisy image to its components
                diffusion_times = tf.ones((num_images, 1, 1, 1)) - step * step_size
                noise_rates, signal_rates = self.diffusion_schedule(diffusion_times)
                # return pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2
                pred_noises, pred_noises1, pred_noises2, pred_images1, pred_images2 = self.denoise(
                    noisy_images1, noisy_images2, noisy_images3, noise_rates, signal_rates, training=False
                )
                # pred_noises1, pred_images1, pred_images2 = self.denoise(
                #     noisy_images1, noisy_images2, noise_rates, signal_rates, training=True
                # )
                # network used in eval mode

                # remix the predicted components using the next signal and noise rates
                next_diffusion_times = diffusion_times - step_size
                next_noise_rates, next_signal_rates = self.diffusion_schedule(
                    next_diffusion_times
                )
                next_noisy_images1 = (
                        next_signal_rates * pred_images1 + next_noise_rates * pred_noises1
                )
                next_noisy_images2 = (
                        next_signal_rates * pred_images2 + next_noise_rates * pred_noises2
                )
                # next_noisy_images3 = (
                #         next_signal_rates * pred_images3 + next_noise_rates * pred_noises3
                # )

            generated_images1, generated_images2 = self.denormalize(pred_images1,pred_images2)

            #
            # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            # for row in range(num_rows):
            #     for col in range(num_cols):
            #         index = row * num_cols + col
            #         plt.subplot(num_rows, num_cols, index + 1)
            #         plt.imshow(generated_images1[index])
            #         plt.axis("off")
            # plt.tight_layout()
            # plt.savefig(Image_save.format("1", epoch))
            # plt.cla()
            # plt.close()
            # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            # for row in range(num_rows):
            #     for col in range(num_cols):
            #         index = row * num_cols + col
            #         plt.subplot(num_rows, num_cols, index + 1)
            #         plt.imshow(img2[index])
            #         plt.axis("off")
            # plt.tight_layout()
            # plt.savefig(Image_save.format("each", "provided_binary_input"))
            # plt.cla()
            # plt.close()
            # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            # for row in range(num_rows):
            #     for col in range(num_cols):
            #         index = row * num_cols + col
            #         plt.subplot(num_rows, num_cols, index + 1)
            #         plt.imshow(img3[index])
            #         plt.axis("off")
            # plt.tight_layout()
            # plt.savefig(Image_save.format("each", "provided_random_input"))
            # plt.cla()
            # plt.close()


            for i in range(num_images):
                # _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                _, axes = plt.subplots(1, 3, figsize=(num_cols * 2.0, 2.0))
                axes[0].imshow(img2[i, :, :, :])
                axes[0].set_title('Binary Label', fontsize=10)
                axes[1].imshow(img3[i, :, :, :])
                axes[1].set_title('Target Image', fontsize=10)
                axes[2].imshow(generated_images1[i, :, :, :])
                axes[2].set_title('DIF Predicted Image', fontsize=10)
                plt.tight_layout()
                # plt.savefig(Image_savex.format(i, epoch + 1), dpi=1200)
                plt.rcParams['figure.dpi'] = 300
                plt.rcParams['savefig.dpi'] = 300
                plt.savefig(Image_savex.format(i))
                plt.cla()
                plt.close()
            # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            # for row in range(num_rows):
            #     for col in range(num_cols):
            #         index = row * num_cols + col
            #         plt.subplot(num_rows, num_cols, index + 1)
            #         plt.imshow(generated_images3[index])
            #         plt.axis("off")
            # plt.tight_layout()
            # plt.savefig(Image_save.format("3"))
            # plt.cla()
            # plt.close()

            # xyz = img[3, :, :, :]
            # plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
            # for row in range(num_rows):
            #     for col in range(num_cols):
            #         index = row * num_cols + col
            #         plt.subplot(num_rows, num_cols, index + 1)
            #         plt.imshow(xyz[index])
            #         plt.axis("off")
            # plt.tight_layout()
            # plt.savefig(Image_save.format("img"))
            # plt.cla()
            # plt.close()
    # def plot_images_test(self, logs=None, num_rows=3, num_cols=6, THIS_PATH=None):
    #         # plot random generated images for visual evaluation of generation quality
    #         Image_save = THIS_PATH + '/prediction_image_diffusion_outputs/img_{}.png'
    #         print('Image_save', Image_save)
    #
    #
    #
    #         generated_images1, generated_images2, generated_images3 = self.generate_test(
    #             num_images=num_rows * num_cols,
    #             diffusion_steps=self.plot_diffusion_steps,
    #         )
    #
    #         plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
    #         for row in range(num_rows):
    #             for col in range(num_cols):
    #                 index = row * num_cols + col
    #                 plt.subplot(num_rows, num_cols, index + 1)
    #                 plt.imshow(generated_images1[index])
    #                 plt.axis("off")
    #         plt.tight_layout()
    #         plt.savefig(Image_save.format("1"))
    #         plt.cla()
    #         plt.close()
    #         plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
    #         for row in range(num_rows):
    #             for col in range(num_cols):
    #                 index = row * num_cols + col
    #                 plt.subplot(num_rows, num_cols, index + 1)
    #                 plt.imshow(generated_images2[index])
    #                 plt.axis("off")
    #         plt.tight_layout()
    #         plt.savefig(Image_save.format("2"))
    #         plt.cla()
    #         plt.close()
    #         plt.figure(figsize=(num_cols * 2.0, num_rows * 2.0))
    #         for row in range(num_rows):
    #             for col in range(num_cols):
    #                 index = row * num_cols + col
    #                 plt.subplot(num_rows, num_cols, index + 1)
    #                 plt.imshow(generated_images3[index])
    #                 plt.axis("off")
    #         plt.tight_layout()
    #         plt.savefig(Image_save.format("3"))
    #         plt.cla()
    #         plt.close()
    #     # plt.show()
    #     # plt.close()


def PSNR(y_true, y_pred):

    return - 10.0 * K.log(K.mean(K.square(y_pred - y_true))) / K.log(10.0)

def t_func(arg):
        # arg = np.array(arg)
        arg = tf.convert_to_tensor(arg, dtype=tf.float32)
        return arg
def dice_coeff(y_true, y_pred):
    smooth = 1.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    return score

def Jaccard_index(y_true, y_pred):
    smooth = 100.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    score = (intersection + smooth) / (union + smooth)
    return score
##################################


def rand_bin_array(K, N):
        arr = np.zeros(N)
        arr[:K] = 1
        # np.random.shuffle(arr)
        return arr


def _to_tensor(x, dtype):
    x = tf.convert_to_tensor(x)
    if x.dtype != dtype:
        x = tf.cast(x, dtype)
    return x


def true_false_positive_loss(y_true, y_pred, p_labels=0, label_smoothing=0, value=0):
    # y_pred_f = tf.reshape(y_pred, [-1])

    # y_pred_f = tf.reshape(y_pred, [-1])
    # this_size = K.int_shape(y_pred_f)[0]
    # # arr_len = this_size
    # # num_ones = 1
    # # arr = np.zeros(arr_len, dtype=int)
    # # if this_size is not None:
    # #      num_ones= np.int32((this_size * value * 100) / 100)
    # #      idx = np.random.choice(range(arr_len), num_ones, replace=False)
    # #      arr[idx] = 1
    # #      p_labels = arr
    # # else:
    # #      p_labels = np.random.randint(2, size=this_size)
    # if this_size is not None:
    #      p_labels = np.random.binomial(1, value, size=this_size)
    #      p_labels = tf.reshape(p_labels, y_pred.get_shape())
    # else:
    #      p_labels =  y_pred

    # p_lprint ('num_classes .....///', num_classes.shape[0])abels = tf.constant(y_pred_f)
    # print ('tf.size(y_pred_f) .....///', tf.size(y_pred_f))
    # num_classes = tf.dtypes.cast((tf.dtypes.cast(tf.size(y_pred_f), tf.int32) *  tf.dtypes.cast(value, tf.int32) * 100) / 100, tf.int32)

    # num_classes = 50
    # print ('num_classes .....', num_classes)
    # p_labels = tf.one_hot(tf.dtypes.cast(tf.zeros_like(y_pred_f), tf.int32), num_classes, 1, 0)
    # p_labels = tf.reduce_max(p_labels, 0)
    # p_labels = tf.reshape(p_labels, tf.shape(y_pred))
    # y_pred = K.constant(y_pred) if not tf.contrib.framework.is_tensor(y_pred) else y_pred
    # y_true = K.cast(y_true, y_pred.dtype)

    if label_smoothing != 0:
        smoothing = K.cast_to_floatx(label_smoothing)

        def _smooth_labels():
            num_classes = K.cast(K.shape(y_true)[1], y_pred.dtype)
            return y_true * (1.0 - smoothing) + (smoothing / num_classes)

        y_true = K.switch(K.greater(smoothing, 0), _smooth_labels, lambda: y_true)

    C11 = tf.math.multiply(y_true, y_pred)
    c_y_pred = 1 - y_pred
    C12 = tf.math.multiply(y_true, c_y_pred)
    weighted_y_pred_u = tf.math.multiply(K.cast(p_labels, y_pred.dtype), y_pred)
    weighted_y_pred_d = 1 - weighted_y_pred_u
    y_pred = tf.math.add(tf.math.multiply(C11, weighted_y_pred_u), tf.math.multiply(C12, weighted_y_pred_d))

    # y_pred /= tf.reduce_sum(y_pred,
    #                             reduction_indices=len(y_pred.get_shape()) - 1,
    #                             keep_dims=True)
    #     # manual computation of crossentropy
    # _EPSILON = 10e-8
    # epsilon = _to_tensor(_EPSILON, y_pred.dtype.base_dtype)
    # y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

    # loss = - tf.reduce_sum(y_true * tf.log(y_pred),
    #                            reduction_indices=len(y_pred.get_shape()) - 1)

    loss = Jaccard_loss(y_true, y_pred)
    # with tf.GradientTape() as t:
    #     t.watch(y_pred)
    #     dpred = t.gradient(loss, y_pred)

    return loss

    # return K.categorical_crossentropy(y_true, y_pred, from_logits=from_logits)


def false_true_negative_loss(y_true, y_pred, p_labels=0, label_smoothing=0, value=0):
    # arr_len = this_size
    # num_ones = 1
    # arr = np.zeros(arr_len, dtype=int)
    # if this_size is not None:
    #      num_ones= np.int32((this_size * value * 100) / 100)
    #      idx = np.random.choice(range(arr_len), num_ones, replace=False)
    #      arr[idx] = 1
    #      p_labels = arr
    # else:
    #      p_labels = np.random.randint(2, size=this_size)
    # np.random.binomial(1, 0.34, size=10)

    # if this_size is not None:
    #     this_value= np.int32((this_size * value * 100) / 100)
    # else:
    #     this_value =  1

    # p_labels = np.random.randint(2, size=this_size)

    # p_labels = tf.constant(y_pred_f)
    # print ('tf.size(y_pred_f) .....///', tf.size(y_pred_f))
    # num_classes = tf.dtypes.cast((tf.dtypes.cast(tf.size(y_pred_f), tf.int32) *  tf.dtypes.cast(value, tf.int32) * 100) / 100, tf.int32)
    # num_classes = 50
    # print ('num_classes .....', num_classes)
    # p_labels = tf.one_hot(tf.dtypes.cast(tf.zeros_like(y_pred_f), tf.int32), num_classes, 1, 0)
    # # p_labels = tf.reduce_max(p_labels, 0)
    # p_labels = tf.reshape(p_labels, tf.shape(y_pred))
    # y_pred = K.constant(y_pred) if not tf.contrib.framework.is_tensor(y_pred) else y_pred
    # y_true = K.cast(y_true, y_pred.dtype)

    if label_smoothing != 0:
        smoothing = K.cast_to_floatx(label_smoothing)

        def _smooth_labels():
            num_classes = K.cast(K.shape(y_true)[1], y_pred.dtype)
            return y_true * (1.0 - smoothing) + (smoothing / num_classes)

        y_true = K.switch(K.greater(smoothing, 0), _smooth_labels, lambda: y_true)

    c_y_true = 1 - y_true
    c_y_pred = 1 - y_pred
    C21 = tf.math.multiply(c_y_true, y_pred)

    C22 = tf.math.multiply(c_y_true, c_y_pred)
    weighted_y_pred_u = tf.math.multiply(K.cast(p_labels, y_pred.dtype), y_pred)
    weighted_y_pred_d = 1 - weighted_y_pred_u

    y_pred = tf.math.add(tf.math.multiply(C21, weighted_y_pred_u), tf.math.multiply(C22, weighted_y_pred_d))
    # y_pred /= tf.reduce_sum(y_pred,
    #                             reduction_indices=len(y_pred.get_shape()) - 1,
    #                             keep_dims=True)
    #     # manual computation of crossentropy
    # _EPSILON = 10e-8
    # epsilon = _to_tensor(_EPSILON, y_pred.dtype.base_dtype)
    # y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

    # loss = - tf.reduce_sum(y_true * tf.log(y_pred),
    #                            reduction_indices=len(y_pred.get_shape()) - 1)
    # with tf.GradientTape() as t:
    #     t.watch(y_pred)
    #     dpred = t.gradient(loss, y_pred)
    y_true = 1 - y_true
    loss = Jaccard_loss(y_true, y_pred)

    return loss


def penalty_loss_trace_normalized_confusion_matrix(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred

    tp = K.sum(y_true * y_pred)
    fn = K.sum(y_true * neg_y_pred)
    sum1 = tp + fn

    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    sum2 = fp + tn

    tp_n = tp / sum1
    fn_n = fn / sum1
    fp_n = fp / sum2
    tn_n = tn / sum2
    trace = (tf.math.square(tp_n) + tf.math.square(tn_n) + tf.math.square(fn_n) + tf.math.square(fp_n))

    return  1 - trace * 0.5


def p_loss(y_true, y_pred):
    smooth = 100.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

    pg1 = (2. * (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)) * tf.reduce_sum(y_true_f)
    pg2 = (2. * intersection + smooth)
    pg3 = K.square(tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    pg = (pg1 - pg2) / pg3

    # w = tf.Variable(y_pred_f, trainable=True)
    # with tf.GradientTape() as t:
    #      t.watch(y_pred_f)
    #
    # pg = t.gradient(score, y_pred_f)

    # pg = K.gradients(score, y_pred_f)[0]
    # pg = K.sqrt(sum([K.sum(K.square(g)) for g in pg_t]))

    return score, pg


def constrain(y_true, y_pred):
    loss, g = p_loss(y_true, y_pred)
    return loss


def constrain_loss(y_true, y_pred):
    return 1 - constrain(y_true, y_pred)


# def augmented_Lagrangian_loss(y_true, y_pred, augment_Lagrangian=1):

#     C_value, pgrad = p_loss(y_true, y_pred)
#     Ld, grad1 = loss_down(y_true, y_pred, from_logits=False, label_smoothing=0, value=C_value)
#     Lu, grad2 = loss_up(y_true, y_pred, from_logits=False, label_smoothing=0, value=C_value)
#     ploss = 1 - C_value
#     # adaptive lagrange multiplier
#     _EPSILON = 10e-8
#     if all(v is not None for v in [grad1, grad2, pgrad]):
#          alm = - ((grad1 + grad2) / pgrad + _EPSILON)
#     else:
#          alm =  augment_Lagrangian
#     ploss = ploss * alm
#     total_loss = Ld + Lu + ploss
#     return total_loss
def calculate_gradient(y_true, y_pred):
    constrain_l = constrain_loss(y_true, y_pred)
    this_value = (-1 * constrain_l) + 1
    y_pred_f = tf.reshape(y_pred, [-1])
    this_size = K.int_shape(y_pred_f)[0]
    if this_size is not None:
        #  numpy.random.rand(4)
        #  p_labels = np.random.binomial(1, this_value, size=this_size)
        p_labels_g = rand_bin_array(this_value, this_size)
        p_labels_g = my_func(np.array(p_labels_g, dtype=np.float32))
        # p_labels = tf.dtypes.cast((tf.dtypes.cast(tf.size(p_labels), tf.int32)
        p_labels_g = tf.reshape(p_labels_g, y_pred.get_shape())

    else:
        p_labels_g = 0

    loss1 = true_false_positive_loss(y_true, y_pred, p_labels=p_labels_g, label_smoothing=0, value=this_value)
    loss2 = false_true_negative_loss(y_true, y_pred, p_labels=p_labels_g, label_smoothing=0, value=this_value)

    g_loss1 = K.sum(K.gradients(loss1, y_pred)[0])
    g_loss2 = K.sum(K.gradients(loss2, y_pred)[0])
    # cg_loss = K.sum(K.gradients(losses.categorical_crossentropy(y_true, y_pred), y_pred)[0])
    # pg_loss = K.sum(K.gradients(penalty_loss_trace_normalized_confusion_matrix(y_true, y_pred), y_pred)[0])

    return g_loss1, g_loss2


#
# def calculate_gradient(y_true, y_pred, loss1, loss2):
#
#         # w = tf.Variable(y_pred,  trainable=True)
#         # with tf.GradientTape(persistent=True) as t:
#         #       t.watch(y_pred)
#         #
#         # g_loss1 = t.gradient(loss1, y_pred)
#         # g_loss2 = t.gradient(loss2, y_pred)
#
#         g_loss1 = K.sum(K.gradients(loss1, y_pred)[0])
#         g_loss2 =K.sum(K.gradients(loss2, y_pred)[0])
#         # g_loss1 = K.sqrt(sum([K.sum(K.square(g)) for g in g_loss1_t]))
#         # g_loss2 = K.sqrt(sum([K.sum(K.square(g)) for g in g_loss2_t]))
#         # loss, g_constrain = p_loss (y_true, y_pred)
#         loss, g_constrain = p_loss(y_true, y_pred)
#         return g_loss1, g_loss2, g_constrain

def my_func(arg):
    arg = tf.convert_to_tensor(arg, dtype=tf.float32)
    return tf.matmul(arg, arg) + arg


def Adaptive_Lagrange_Multiplier(y_pred, y_true):
    smooth = 1.

    augment_Lagrangian = 1
    # if all(v is not None for v in [Gloss1, Gloss2, Gloss3]):
    if y_pred is not None:

        loss, g_constrain = p_loss(y_true, y_pred)
        g_loss1, g_loss2 = calculate_gradient(y_true, y_pred)

        res = (g_loss1 + g_loss2 + smooth) / (g_constrain + smooth)
        # res = (g_loss1 + g_loss2 ) / (g_constrain )
        # res = ((K.sum(Gloss1) + K.sum(Gloss2)))

        # losses.categorical_crossentropy(y_true,
        #                              y_pred) + penalty_loss_trace_normalized_confusion_matrix(
        # y_true, y_pred)

        return res * (K.sum(y_true * y_true) / K.sum(y_true * y_true))
    else:
        # print("adaptive_lagrange_multiplier", augment_Lagrangian)
        return K.sum(y_true * y_true) / K.sum(y_true * y_true)


def Individual_loss(y_true, y_pred):
    # C_value = p_loss(y_true, y_pred)
    constrain_l = constrain_loss(y_true, y_pred)
    this_value = (-1 * constrain_l) + 1
    y_pred_f = tf.reshape(y_pred, [-1])
    this_size = K.int_shape(y_pred_f)[0]
    if this_size is not None:
        #  numpy.random.rand(4)
        #  p_labels = np.random.binomial(1, this_value, size=this_size)
        p_labels = rand_bin_array(this_value, this_size)
        p_labels = my_func(np.array(p_labels, dtype=np.float32))
        # p_labels = tf.dtypes.cast((tf.dtypes.cast(tf.size(p_labels), tf.int32)
        p_labels = tf.reshape(p_labels, y_pred.get_shape())

    else:
        p_labels = 0

    loss1 = true_false_positive_loss(y_true, y_pred, p_labels=p_labels, label_smoothing=0, value=this_value)
    loss2 = false_true_negative_loss(y_true, y_pred, p_labels=p_labels, label_smoothing=0, value=this_value)
    # grad1, grad2, pgrad = calculate_gradient(y_true, y_pred, loss1, loss2)

    # ploss = 1 - C_value
    # adaptive lagrange multiplier
    # adaptive_lagrange_multiplier(y_true, y_pred):
    # _EPSILON = 10e-8
    # if all(v is not None for v in [grad1, grad2, pgrad]):
    #     return (((grad1 + grad2) + _EPSILON) / pgrad + _EPSILON)
    # else:
    #     return  augment_Lagrangian
    # ploss = ploss * alm
    lm = Adaptive_Lagrange_Multiplier(y_pred, y_true)

    # outF = open(
    #     os.path.join('/home/kbronik/Desktop/IE_MULTIINPUT/CNN_multiinputs_singleoutput_modified_Keras/utils/this.txt'),
    #     "w")
    # parsed_line = str(lm)
    # outF.writelines(parsed_line)
    # outF.close()

    to_loss = loss1 + loss2 + (lm * constrain_l)
    return to_loss + losses.categorical_crossentropy(y_true,
                                                     y_pred) + penalty_loss_trace_normalized_confusion_matrix(
        y_true, y_pred)


def Symmetric_Hausdorf_loss(y_true, y_pred):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    # Calculating the forward HD: mean(min(each col))
    left = K.maximum(K.minimum(y_true - y_pred, inf), -inf)

    # Calculating the reverse HD: mean(min(each row))
    right = K.maximum(K.minimum(y_pred - y_true, inf), -inf)
    # Calculating mhd
    res = K.maximum(left, right)
    return K.max(res)

def Jaccard_loss(y_true, y_pred):
    loss = 1 - Jaccard_index(y_true, y_pred)
    return loss

def Dice_loss(y_true, y_pred):
    loss = 1 - dice_coeff(y_true, y_pred)
    return loss

def Combi_Dist_loss(y_true, y_pred):
    y_truec = K.l2_normalize(y_true, axis=-1)
    y_predc = K.l2_normalize(y_pred, axis=-1)

    #loss1 = K.sum(K.abs(y_pred - y_true), axis=-1) + K.mean(K.square(y_pred - y_true), axis=-1)
    #loss2 = -K.mean(y_true_c * y_pred_c, axis=-1) + 100. * K.mean(diff, axis=-1)
    #loss = K.max(loss1+ loss2)
    return K.maximum(K.maximum(K.sum(K.abs(y_pred - y_true), axis=-1) , K.mean(K.square(y_pred - y_true), axis=-1)), -K.sum(y_truec * y_predc, axis=-1))

def accuracy_loss(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    fn = K.sum(y_true * neg_y_pred)
    tp = K.sum(y_true * y_pred)
    acc = (tp + tn) / (tp + tn + fn + fp)
    return 1.0 - acc


def specificity(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    spec = tn / (tn + fp + K.epsilon())
    return spec


def specificity_loss(y_true, y_pred):
        return 1.0 - specificity(y_true, y_pred)


def sensitivity(y_true, y_pred):
    # neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fn = K.sum(y_true * neg_y_pred)
    tp = K.sum(y_true * y_pred)
    sens = tp / (tp + fn + K.epsilon())
    return sens

def sensitivity_loss(y_true, y_pred):
        return 1.0 - sensitivity(y_true, y_pred)

def precision(y_true, y_pred):
    neg_y_true = 1 - y_true
    # neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tp = K.sum(y_true * y_pred)
    pres = tp / (tp + fp + K.epsilon())
    return pres

def precision_loss(y_true, y_pred):
        return 1.0 - precision(y_true, y_pred)
def concatenated_loss(y_true, y_pred):
    loss = losses.binary_crossentropy(y_true, y_pred) + Dice_loss(y_true, y_pred) + Jaccard_loss(y_true, y_pred) + \
           Combi_Dist_loss(y_true, y_pred) + Symmetric_Hausdorf_loss(y_true, y_pred) + \
           specificity_loss(y_true, y_pred) + sensitivity_loss(y_true, y_pred) + precision_loss(y_true, y_pred) \
           + accuracy_loss(y_true, y_pred) + Individual_loss(y_true, y_pred)
    #loss = losses.categorical_crossentropy(y_true, y_pred)
    return loss

def build_and_compile_models(settings, strategy):

    # if not os.path.exists(os.path.join(settings['model_saved_paths'],
    #                                    settings['modelname'])):
    #     os.mkdir(os.path.join(settings['model_saved_paths'],
    #                           settings['modelname']))
    # if not os.path.exists(os.path.join(settings['model_saved_paths'],
    #                                    settings['modelname'], 'models')):
    #     os.mkdir(os.path.join(settings['model_saved_paths'],
    #                           settings['modelname'], 'models'))
    # if settings['debug']:
    #     if not os.path.exists(os.path.join(settings['model_saved_paths'],
    #                                        settings['modelname'],
    #                                        '.train')):
    #         os.mkdir(os.path.join(settings['model_saved_paths'],
    #                               settings['modelname'],
    #                               '.train'))
    #
    #     # optimizer = keras.optimizers.RMSprop(lr=0.0001, clipvalue=1.0, clipnorm=1.0)
    #     # optimizer = keras.optimizers.rmsprop_v2.RMSprop(learning_rate=0.0001, clipvalue=1.0, clipnorm=1.0)
    #     # print('\x1b[6;30;45m' + '              ' + '\x1b[0m')
    #     # print('\x1b[6;30;45m' + 'Optimizer  is:' + '\x1b[0m')
    #     # print(optimizer)
    #     # print('\x1b[6;30;45m' + '              ' + '\x1b[0m')

    # strategy = tf.distribute.experimental.MultiWorkerMirroredStrategy()
    # options = tf.data.Options()
    # options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy

    # Open a strategy scope.
    widths = [32, 64, 96, 128]
    if settings['gpu_set'] is True:
        with strategy.scope():

            model = BuildDiffusionModel(image_size=settings['image_size'], widths=widths, block_depth=settings['block_depth'],
                                        max_signal_rate=settings['max_signal_rate'], min_signal_rate=settings['min_signal_rate'],
                                        kid_image_size=settings['kid_image_size'], batch_size=settings['batch_size'],
                                        kid_diffusion_steps=settings['kid_diffusion_steps'],
                                        plot_diffusion_steps=settings['plot_diffusion_steps'], ema=settings['ema'])

            model.compile(
                # optimizer=tf.keras.optimizers.Adam(learning_rate=settings['learning_rate']),
                optimizer=keras.optimizers.experimental.AdamW(
                    learning_rate=settings['learning_rate'], weight_decay=settings['weight_decay']
                ),
                loss=keras.losses.mean_absolute_error,
                # loss=compute_loss_N,
            )

    else:
        model = BuildDiffusionModel(image_size=settings['image_size'], widths=widths, block_depth=settings['block_depth'],
                                    max_signal_rate=settings['max_signal_rate'], min_signal_rate=settings['min_signal_rate'],
                                    kid_image_size=settings['kid_image_size'], batch_size=settings['batch_size'],
                                    kid_diffusion_steps=settings['kid_diffusion_steps'],
                                    plot_diffusion_steps=settings['plot_diffusion_steps'], ema=settings['ema'])

        model.compile(
            # optimizer=tf.keras.optimizers.Adam(learning_rate=settings['learning_rate']),
            optimizer=keras.optimizers.experimental.AdamW(
                learning_rate=settings['learning_rate'], weight_decay=settings['weight_decay']
            ),
            loss=keras.losses.mean_absolute_error,
            # loss=compute_loss_N,
        )
    # try:
    #     model = tf.keras.utils.multi_gpu_model(model, cpu_relocation=True)
    #     print("Training model using multiple GPUs..")
    # except:
    #     print("Training model using single GPU or CPU..")

    net_model_1 = 'model_1'
    # net_weights_1 = os.path.join(settings['model_saved_paths'],
    #                             settings['modelname'],
    #                             'models', net_model_1 + '.hdf5')

    network1 = {}
    network1['model'] = model
    # network1['weights'] = net_weights_1
    network1['history'] = None
    network1['special_name_1'] = net_model_1

    #
    #
    if settings['load_weights'] is True:

        network1['model'].load_weights(checkpoint_path)



    return network1


THIS_PATH = os.path.split(os.path.realpath(__file__))[0]
Image_save = THIS_PATH + '/diffusion_temporary_image_outputs_extra/img_{}_epoch_{}.png'


def PSNR(y_true, y_pred):

    return - 10.0 * K.log(K.mean(K.square(y_pred - y_true))) / K.log(10.0)

def t_func(arg):
        # arg = np.array(arg)
        arg = tf.convert_to_tensor(arg, dtype=tf.float32)
        return arg

def dice_coeff(y_true, y_pred):
    smooth = 1.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    return score

def Jaccard_index(y_true, y_pred):
    smooth = 100.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    union = tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) - intersection
    score = (intersection + smooth) / (union + smooth)
    return score
##################################


def rand_bin_array(K, N):
        arr = np.zeros(N)
        arr[:K] = 1
        # np.random.shuffle(arr)
        return arr


def _to_tensor(x, dtype):
    x = tf.convert_to_tensor(x)
    if x.dtype != dtype:
        x = tf.cast(x, dtype)
    return x


def true_false_positive_loss(y_true, y_pred, p_labels=0, label_smoothing=0, value=0):
    # y_pred_f = tf.reshape(y_pred, [-1])

    # y_pred_f = tf.reshape(y_pred, [-1])
    # this_size = K.int_shape(y_pred_f)[0]
    # # arr_len = this_size
    # # num_ones = 1
    # # arr = np.zeros(arr_len, dtype=int)
    # # if this_size is not None:
    # #      num_ones= np.int32((this_size * value * 100) / 100)
    # #      idx = np.random.choice(range(arr_len), num_ones, replace=False)
    # #      arr[idx] = 1
    # #      p_labels = arr
    # # else:
    # #      p_labels = np.random.randint(2, size=this_size)
    # if this_size is not None:
    #      p_labels = np.random.binomial(1, value, size=this_size)
    #      p_labels = tf.reshape(p_labels, y_pred.get_shape())
    # else:
    #      p_labels =  y_pred

    # p_lprint ('num_classes .....///', num_classes.shape[0])abels = tf.constant(y_pred_f)
    # print ('tf.size(y_pred_f) .....///', tf.size(y_pred_f))
    # num_classes = tf.dtypes.cast((tf.dtypes.cast(tf.size(y_pred_f), tf.int32) *  tf.dtypes.cast(value, tf.int32) * 100) / 100, tf.int32)

    # num_classes = 50
    # print ('num_classes .....', num_classes)
    # p_labels = tf.one_hot(tf.dtypes.cast(tf.zeros_like(y_pred_f), tf.int32), num_classes, 1, 0)
    # p_labels = tf.reduce_max(p_labels, 0)
    # p_labels = tf.reshape(p_labels, tf.shape(y_pred))
    # y_pred = K.constant(y_pred) if not tf.contrib.framework.is_tensor(y_pred) else y_pred
    # y_true = K.cast(y_true, y_pred.dtype)

    if label_smoothing != 0:
        smoothing = K.cast_to_floatx(label_smoothing)

        def _smooth_labels():
            num_classes = K.cast(K.shape(y_true)[1], y_pred.dtype)
            return y_true * (1.0 - smoothing) + (smoothing / num_classes)

        y_true = K.switch(K.greater(smoothing, 0), _smooth_labels, lambda: y_true)

    C11 = tf.math.multiply(y_true, y_pred)
    c_y_pred = 1 - y_pred
    C12 = tf.math.multiply(y_true, c_y_pred)
    weighted_y_pred_u = tf.math.multiply(K.cast(p_labels, y_pred.dtype), y_pred)
    weighted_y_pred_d = 1 - weighted_y_pred_u
    y_pred = tf.math.add(tf.math.multiply(C11, weighted_y_pred_u), tf.math.multiply(C12, weighted_y_pred_d))

    # y_pred /= tf.reduce_sum(y_pred,
    #                             reduction_indices=len(y_pred.get_shape()) - 1,
    #                             keep_dims=True)
    #     # manual computation of crossentropy
    # _EPSILON = 10e-8
    # epsilon = _to_tensor(_EPSILON, y_pred.dtype.base_dtype)
    # y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

    # loss = - tf.reduce_sum(y_true * tf.log(y_pred),
    #                            reduction_indices=len(y_pred.get_shape()) - 1)

    loss = Jaccard_loss(y_true, y_pred)
    # with tf.GradientTape() as t:
    #     t.watch(y_pred)
    #     dpred = t.gradient(loss, y_pred)

    return loss

    # return K.categorical_crossentropy(y_true, y_pred, from_logits=from_logits)


def false_true_negative_loss(y_true, y_pred, p_labels=0, label_smoothing=0, value=0):
    # arr_len = this_size
    # num_ones = 1
    # arr = np.zeros(arr_len, dtype=int)
    # if this_size is not None:
    #      num_ones= np.int32((this_size * value * 100) / 100)
    #      idx = np.random.choice(range(arr_len), num_ones, replace=False)
    #      arr[idx] = 1
    #      p_labels = arr
    # else:
    #      p_labels = np.random.randint(2, size=this_size)
    # np.random.binomial(1, 0.34, size=10)

    # if this_size is not None:
    #     this_value= np.int32((this_size * value * 100) / 100)
    # else:
    #     this_value =  1

    # p_labels = np.random.randint(2, size=this_size)

    # p_labels = tf.constant(y_pred_f)
    # print ('tf.size(y_pred_f) .....///', tf.size(y_pred_f))
    # num_classes = tf.dtypes.cast((tf.dtypes.cast(tf.size(y_pred_f), tf.int32) *  tf.dtypes.cast(value, tf.int32) * 100) / 100, tf.int32)
    # num_classes = 50
    # print ('num_classes .....', num_classes)
    # p_labels = tf.one_hot(tf.dtypes.cast(tf.zeros_like(y_pred_f), tf.int32), num_classes, 1, 0)
    # # p_labels = tf.reduce_max(p_labels, 0)
    # p_labels = tf.reshape(p_labels, tf.shape(y_pred))
    # y_pred = K.constant(y_pred) if not tf.contrib.framework.is_tensor(y_pred) else y_pred
    # y_true = K.cast(y_true, y_pred.dtype)

    if label_smoothing != 0:
        smoothing = K.cast_to_floatx(label_smoothing)

        def _smooth_labels():
            num_classes = K.cast(K.shape(y_true)[1], y_pred.dtype)
            return y_true * (1.0 - smoothing) + (smoothing / num_classes)

        y_true = K.switch(K.greater(smoothing, 0), _smooth_labels, lambda: y_true)

    c_y_true = 1 - y_true
    c_y_pred = 1 - y_pred
    C21 = tf.math.multiply(c_y_true, y_pred)

    C22 = tf.math.multiply(c_y_true, c_y_pred)
    weighted_y_pred_u = tf.math.multiply(K.cast(p_labels, y_pred.dtype), y_pred)
    weighted_y_pred_d = 1 - weighted_y_pred_u

    y_pred = tf.math.add(tf.math.multiply(C21, weighted_y_pred_u), tf.math.multiply(C22, weighted_y_pred_d))
    # y_pred /= tf.reduce_sum(y_pred,
    #                             reduction_indices=len(y_pred.get_shape()) - 1,
    #                             keep_dims=True)
    #     # manual computation of crossentropy
    # _EPSILON = 10e-8
    # epsilon = _to_tensor(_EPSILON, y_pred.dtype.base_dtype)
    # y_pred = tf.clip_by_value(y_pred, epsilon, 1. - epsilon)

    # loss = - tf.reduce_sum(y_true * tf.log(y_pred),
    #                            reduction_indices=len(y_pred.get_shape()) - 1)
    # with tf.GradientTape() as t:
    #     t.watch(y_pred)
    #     dpred = t.gradient(loss, y_pred)
    y_true = 1 - y_true
    loss = Jaccard_loss(y_true, y_pred)

    return loss


def penalty_loss_trace_normalized_confusion_matrix(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred

    tp = K.sum(y_true * y_pred)
    fn = K.sum(y_true * neg_y_pred)
    sum1 = tp + fn

    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    sum2 = fp + tn

    tp_n = tp / sum1
    fn_n = fn / sum1
    fp_n = fp / sum2
    tn_n = tn / sum2
    trace = (tf.math.square(tp_n) + tf.math.square(tn_n) + tf.math.square(fn_n) + tf.math.square(fp_n))

    return  1 - trace * 0.5


def p_loss(y_true, y_pred):
    smooth = 100.
    # Flatten
    y_true_f = tf.reshape(y_true, [-1])
    y_pred_f = tf.reshape(y_pred, [-1])
    intersection = tf.reduce_sum(y_true_f * y_pred_f)
    score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)

    pg1 = (2. * (tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)) * tf.reduce_sum(y_true_f)
    pg2 = (2. * intersection + smooth)
    pg3 = K.square(tf.reduce_sum(y_true_f) + tf.reduce_sum(y_pred_f) + smooth)
    pg = (pg1 - pg2) / pg3

    # w = tf.Variable(y_pred_f, trainable=True)
    # with tf.GradientTape() as t:
    #      t.watch(y_pred_f)
    #
    # pg = t.gradient(score, y_pred_f)

    # pg = K.gradients(score, y_pred_f)[0]
    # pg = K.sqrt(sum([K.sum(K.square(g)) for g in pg_t]))

    return score, pg


def constrain(y_true, y_pred):
    loss, g = p_loss(y_true, y_pred)
    return loss


def constrain_loss(y_true, y_pred):
    return 1 - constrain(y_true, y_pred)


# def augmented_Lagrangian_loss(y_true, y_pred, augment_Lagrangian=1):

#     C_value, pgrad = p_loss(y_true, y_pred)
#     Ld, grad1 = loss_down(y_true, y_pred, from_logits=False, label_smoothing=0, value=C_value)
#     Lu, grad2 = loss_up(y_true, y_pred, from_logits=False, label_smoothing=0, value=C_value)
#     ploss = 1 - C_value
#     # adaptive lagrange multiplier
#     _EPSILON = 10e-8
#     if all(v is not None for v in [grad1, grad2, pgrad]):
#          alm = - ((grad1 + grad2) / pgrad + _EPSILON)
#     else:
#          alm =  augment_Lagrangian
#     ploss = ploss * alm
#     total_loss = Ld + Lu + ploss
#     return total_loss
def calculate_gradient(y_true, y_pred):
    constrain_l = constrain_loss(y_true, y_pred)
    this_value = (-1 * constrain_l) + 1
    y_pred_f = tf.reshape(y_pred, [-1])
    this_size = K.int_shape(y_pred_f)[0]
    if this_size is not None:
        #  numpy.random.rand(4)
        #  p_labels = np.random.binomial(1, this_value, size=this_size)
        p_labels_g = rand_bin_array(this_value, this_size)
        p_labels_g = my_func(np.array(p_labels_g, dtype=np.float32))
        # p_labels = tf.dtypes.cast((tf.dtypes.cast(tf.size(p_labels), tf.int32)
        p_labels_g = tf.reshape(p_labels_g, y_pred.get_shape())

    else:
        p_labels_g = 0

    loss1 = true_false_positive_loss(y_true, y_pred, p_labels=p_labels_g, label_smoothing=0, value=this_value)
    loss2 = false_true_negative_loss(y_true, y_pred, p_labels=p_labels_g, label_smoothing=0, value=this_value)

    g_loss1 = K.sum(K.gradients(loss1, y_pred)[0])
    g_loss2 = K.sum(K.gradients(loss2, y_pred)[0])
    # cg_loss = K.sum(K.gradients(losses.categorical_crossentropy(y_true, y_pred), y_pred)[0])
    # pg_loss = K.sum(K.gradients(penalty_loss_trace_normalized_confusion_matrix(y_true, y_pred), y_pred)[0])

    return g_loss1, g_loss2


#
# def calculate_gradient(y_true, y_pred, loss1, loss2):
#
#         # w = tf.Variable(y_pred,  trainable=True)
#         # with tf.GradientTape(persistent=True) as t:
#         #       t.watch(y_pred)
#         #
#         # g_loss1 = t.gradient(loss1, y_pred)
#         # g_loss2 = t.gradient(loss2, y_pred)
#
#         g_loss1 = K.sum(K.gradients(loss1, y_pred)[0])
#         g_loss2 =K.sum(K.gradients(loss2, y_pred)[0])
#         # g_loss1 = K.sqrt(sum([K.sum(K.square(g)) for g in g_loss1_t]))
#         # g_loss2 = K.sqrt(sum([K.sum(K.square(g)) for g in g_loss2_t]))
#         # loss, g_constrain = p_loss (y_true, y_pred)
#         loss, g_constrain = p_loss(y_true, y_pred)
#         return g_loss1, g_loss2, g_constrain

def my_func(arg):
    arg = tf.convert_to_tensor(arg, dtype=tf.float32)
    return tf.matmul(arg, arg) + arg


def Adaptive_Lagrange_Multiplier(y_pred, y_true):
    smooth = 1.

    augment_Lagrangian = 1
    # if all(v is not None for v in [Gloss1, Gloss2, Gloss3]):
    if y_pred is not None:

        loss, g_constrain = p_loss(y_true, y_pred)
        g_loss1, g_loss2 = calculate_gradient(y_true, y_pred)

        res = (g_loss1 + g_loss2 + smooth) / (g_constrain + smooth)
        # res = (g_loss1 + g_loss2 ) / (g_constrain )
        # res = ((K.sum(Gloss1) + K.sum(Gloss2)))

        # losses.categorical_crossentropy(y_true,
        #                              y_pred) + penalty_loss_trace_normalized_confusion_matrix(
        # y_true, y_pred)

        return res * (K.sum(y_true * y_true) / K.sum(y_true * y_true))
    else:
        # print("adaptive_lagrange_multiplier", augment_Lagrangian)
        return K.sum(y_true * y_true) / K.sum(y_true * y_true)


# def Individual_loss(y_true, y_pred):
#     # C_value = p_loss(y_true, y_pred)
#     constrain_l = constrain_loss(y_true, y_pred)
#     this_value = (-1 * constrain_l) + 1
#     y_pred_f = tf.reshape(y_pred, [-1])
#     this_size = K.int_shape(y_pred_f)[0]
#     if this_size is not None:
#         #  numpy.random.rand(4)
#         #  p_labels = np.random.binomial(1, this_value, size=this_size)
#         p_labels = rand_bin_array(this_value, this_size)
#         p_labels = my_func(np.array(p_labels, dtype=np.float32))
#         # p_labels = tf.dtypes.cast((tf.dtypes.cast(tf.size(p_labels), tf.int32)
#         p_labels = tf.reshape(p_labels, y_pred.get_shape())
#
#     else:
#         p_labels = 0
#
#     loss1 = true_false_positive_loss(y_true, y_pred, p_labels=p_labels, label_smoothing=0, value=this_value)
#     loss2 = false_true_negative_loss(y_true, y_pred, p_labels=p_labels, label_smoothing=0, value=this_value)
#     # grad1, grad2, pgrad = calculate_gradient(y_true, y_pred, loss1, loss2)
#
#     # ploss = 1 - C_value
#     # adaptive lagrange multiplier
#     # adaptive_lagrange_multiplier(y_true, y_pred):
#     # _EPSILON = 10e-8
#     # if all(v is not None for v in [grad1, grad2, pgrad]):
#     #     return (((grad1 + grad2) + _EPSILON) / pgrad + _EPSILON)
#     # else:
#     #     return  augment_Lagrangian
#     # ploss = ploss * alm
#     lm = Adaptive_Lagrange_Multiplier(y_pred, y_true)
#
#     # outF = open(
#     #     os.path.join('/home/kbronik/Desktop/IE_MULTIINPUT/CNN_multiinputs_singleoutput_modified_Keras/utils/this.txt'),
#     #     "w")
#     # parsed_line = str(lm)
#     # outF.writelines(parsed_line)
#     # outF.close()
#
#     to_loss = loss1 + loss2 + (lm * constrain_l)
#     return to_loss + losses.categorical_crossentropy(y_true,
#                                                      y_pred) + penalty_loss_trace_normalized_confusion_matrix(
#         y_true, y_pred)


def Symmetric_Hausdorf_loss(y_true, y_pred):
    y_true = tf.reshape(y_true, [-1])
    y_pred = tf.reshape(y_pred, [-1])
    # Calculating the forward HD: mean(min(each col))
    left = K.maximum(K.minimum(y_true - y_pred, inf), -inf)

    # Calculating the reverse HD: mean(min(each row))
    right = K.maximum(K.minimum(y_pred - y_true, inf), -inf)
    # Calculating mhd
    res = K.maximum(left, right)
    return K.max(res)

def Jaccard_loss(y_true, y_pred):
    loss = 1 - Jaccard_index(y_true, y_pred)
    return loss

def Dice_loss(y_true, y_pred):
    loss = 1 - dice_coeff(y_true, y_pred)
    return loss

def Combi_Dist_loss(y_true, y_pred):
    y_truec = K.l2_normalize(y_true, axis=-1)
    y_predc = K.l2_normalize(y_pred, axis=-1)

    #loss1 = K.sum(K.abs(y_pred - y_true), axis=-1) + K.mean(K.square(y_pred - y_true), axis=-1)
    #loss2 = -K.mean(y_true_c * y_pred_c, axis=-1) + 100. * K.mean(diff, axis=-1)
    #loss = K.max(loss1+ loss2)
    return K.maximum(K.maximum(K.sum(K.abs(y_pred - y_true), axis=-1) , K.mean(K.square(y_pred - y_true), axis=-1)), -K.sum(y_truec * y_predc, axis=-1))

def accuracy_loss(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    fn = K.sum(y_true * neg_y_pred)
    tp = K.sum(y_true * y_pred)
    acc = (tp + tn) / (tp + tn + fn + fp)
    return 1.0 - acc


def specificity(y_true, y_pred):
    neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tn = K.sum(neg_y_true * neg_y_pred)
    spec = tn / (tn + fp + K.epsilon())
    return spec


def specificity_loss(y_true, y_pred):
        return 1.0 - specificity(y_true, y_pred)


def sensitivity(y_true, y_pred):
    # neg_y_true = 1 - y_true
    neg_y_pred = 1 - y_pred
    fn = K.sum(y_true * neg_y_pred)
    tp = K.sum(y_true * y_pred)
    sens = tp / (tp + fn + K.epsilon())
    return sens

def sensitivity_loss(y_true, y_pred):
        return 1.0 - sensitivity(y_true, y_pred)

def precision(y_true, y_pred):
    neg_y_true = 1 - y_true
    # neg_y_pred = 1 - y_pred
    fp = K.sum(neg_y_true * y_pred)
    tp = K.sum(y_true * y_pred)
    pres = tp / (tp + fp + K.epsilon())
    return pres

def precision_loss(y_true, y_pred):
        return 1.0 - precision(y_true, y_pred)
def concatenated_loss(y_true, y_pred):
    loss = losses.binary_crossentropy(y_true, y_pred) + Dice_loss(y_true, y_pred) + Jaccard_loss(y_true, y_pred) + \
           Combi_Dist_loss(y_true, y_pred) + Symmetric_Hausdorf_loss(y_true, y_pred) + \
           specificity_loss(y_true, y_pred) + sensitivity_loss(y_true, y_pred) + precision_loss(y_true, y_pred) \
           + accuracy_loss(y_true, y_pred)
    #loss = losses.categorical_crossentropy(y_true, y_pred)
    return loss



def compute_loss_N(y_true, y_pred):
    h = tf.keras.losses.Huber()
    kmae = keras.losses.mean_absolute_error(y_true, y_pred)
    # KE = kmae(y_true, y_pred)
    Huber = h(y_true, y_pred)
    con = concatenated_loss(y_true, y_pred)
    return Huber + con + kmae


def da_generator_train(x_train1, x_train2,  x_train3):

    x_train1 = np.array(x_train1)
    x_train2 = np.array(x_train2)
    x_train3 = np.array(x_train3)
    num_samples = int(x_train1.shape[0])

    # print("num_samples", num_samples)
    while True:
        for b in range(0, num_samples):
            x_1 = x_train1[b,:,:,:,:]
            x_2 = x_train2[b,:,:,:,:]
            x_3 = x_train3[b, :, :, :, :]
            # print("x_", x_)

            yield x_1 , x_2, x_3

# def da_generator_test(x_train1, x_train2,  x_train3):
#
#     x_train1 = np.array(x_train1)
#     x_train2 = np.array(x_train2)
#     x_train3 = np.array(x_train3)
#     num_samples = int(x_train1.shape[0])
#
#     # print("num_samples", num_samples)
#     while True:
#         for b in range(0, num_samples):
#             x_1 = x_train1[b, :, :, :]
#             x_2 = x_train2[b, :, :, :]
#             x_3 = x_train3[b, :, :, :]
#             # print("x_", x_)
#
#             yield x_1 , x_2, x_3


def da_generator_valid(x_valid1, x_valid2, x_valid3):

    x_valid1 = np.array(x_valid1)
    x_valid2 = np.array(x_valid2)
    x_valid3 = np.array(x_valid3)
    num_samples = int(x_valid1.shape[0])

    # print("num_samples", num_samples)
    while True:
        for b in range(0, num_samples):
            x_1 = x_valid1[b, :, :, :, :]
            x_2 = x_valid2[b, :, :, :, :]
            x_3 = x_valid3[b, :, :, :, :]
            # print("x_", x_)

            yield x_1 , x_2, x_3


# pixelwise mean absolute error is used as LOSS

# save the best model based on the validation KID metric

checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_weights_only=True,
    monitor="val_kId1",
    mode="min",
    save_best_only=True,
)


def train_model_all_extra(train_model, xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID, settings, thispath):
    # # Disable AutoShard.
    # options = tf.data.Options()
    # options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF
    # xtran1 = xtran1.with_options(options)
    # xval1 = xval1.with_options(options)
    # xtran2= xtran2.with_options(options)
    # xval2 = xval2.with_options(options)
    # xtran3 = xtran3.with_options(options)
    # xval3 = xval3.with_options(options)
    net_weights = os.path.join(thispath, 'checkpoints_extra/', 'diffusion_model.index')
    if os.path.exists(os.path.join(net_weights)):
        print('loading net_weights:', net_weights)
        train_model['model'].load_weights(os.path.join(thispath, checkpoint_path))
    else:
        pass

    train_model['model'].fit(
        da_generator_train(xtran1, xtran2, xtran3),
        epochs=settings['max_epochs'],
        # epochs=1,
        steps_per_epoch=STEP_SIZE_TRAIN,
        validation_data=da_generator_valid(xval1, xval2, xval3),
        validation_steps=STEP_SIZE_VALID,
        verbose=1,
        callbacks=[
            # keras.callbacks.LambdaCallback(on_epoch_end=model.plot_images(epoch=epoch)),
            # keras.callbacks.LambdaCallback(on_epoch_end=model.plot_images),
            # keras.callbacks.LambdaCallback(on_epoch_end=lambda epoch, logs: train_model['model'].plot_images(epoch=epoch)),
            keras.callbacks.LambdaCallback(
                on_epoch_end=lambda epoch, logs: train_model['model'].plot_images_xyz(epoch=epoch, THIS_PATH=thispath,
                                                                                      settings=settings)),
            checkpoint_callback,
        ],
    )



    return train_model

def test_model_all_extra(train_model, xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID, settings, thispath):

    # net_weights = os.path.join(thispath, 'checkpoints_extra/', 'diffusion_model.index')
    # if os.path.exists(os.path.join(net_weights)):
    #     print('loading net_weights:', net_weights)
    #     train_model['model'].load_weights(os.path.join(thispath, checkpoint_path))
    # else:
    #     pass
    train_model['model'].fit(
        da_generator_train(xtran1, xtran2, xtran3),
        epochs=1,
        # epochs=1,
        steps_per_epoch=1,
        validation_data=da_generator_valid(xval1, xval2, xval3),
        validation_steps=1,
        verbose=0
    )
    # train_model['model'].fit()
    print('\x1b[6;30;41m' + "                           " + '\x1b[0m')
    print('\x1b[6;30;41m' + "Loading data into memory..." + '\x1b[0m')
    print('\x1b[6;30;41m' + "                           " + '\x1b[0m')
    # print('train_model[model]', train_model['model'])
    net_weights = os.path.join(thispath, 'checkpoints_extra/', 'diffusion_model.index')
    if os.path.exists(os.path.join(net_weights)):
        try:

            print('loading net_weights:', net_weights)
            train_model['model'].load_weights(os.path.join(thispath, checkpoint_path))
        except:
            print("ERROR: selected does not contain a valid network model")
            time.sleep(1)
            os.kill(os.getpid(), signal.SIGTERM)


    # net_weights = os.path.join(thispath, checkpoint_path)

    # train_model['model'].load_weights(net_weights)
    # print('net_weights:', net_weights)

    train_model['model'].plot_images_xyz_test(THIS_PATH=thispath, settings=settings)


def test_model_all_e_extra(train_model, xtran1, settings, thispath):
    train_model['model'].fit(
        da_generator_train(xtran1, xtran1, xtran1),
        epochs=1,
        # epochs=1,
        steps_per_epoch=1,
        validation_data=da_generator_valid(xtran1, xtran1, xtran1),
        validation_steps=1,
        verbose=0
    )
    # train_model['model'].fit()
    print('\x1b[6;30;41m' + "                           " + '\x1b[0m')
    print('\x1b[6;30;41m' + "Loading data into memory..." + '\x1b[0m')
    print('\x1b[6;30;41m' + "                           " + '\x1b[0m')
    # print('train_model[model]', train_model['model'])
    net_weights = os.path.join(thispath, 'checkpoints_extra/', 'diffusion_model.index')
    if os.path.exists(os.path.join(net_weights)):
        try:

            print('loading net_weights:', net_weights)
            train_model['model'].load_weights(os.path.join(thispath, checkpoint_path))
        except:
            print("ERROR: selected does not contain a valid network model")
            time.sleep(1)
            os.kill(os.getpid(), signal.SIGTERM)

    # net_weights = os.path.join(thispath, checkpoint_path)

    # train_model['model'].load_weights(net_weights)
    print('net_weights:', net_weights)

    train_model['model'].plot_images_test_e(img=xtran1, THIS_PATH=thispath)
