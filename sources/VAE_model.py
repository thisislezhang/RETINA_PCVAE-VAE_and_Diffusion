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


from sources.VAE_seg import  get_network_Gaussian_segmentation



import os
import gc
import keras
import time
from copy import deepcopy
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import TensorBoard, ModelCheckpoint, LambdaCallback
import matplotlib.pyplot as plt

plt.switch_backend('Agg')


from tensorflow.python.ops import math_ops

from matplotlib.colors import NoNorm

if tf.__version__ < "2.2.0":
    from keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
    print('\x1b[6;30;44m' + 'Currently importing callbacks from TensorFlow version:' + '\x1b[0m', tf.__version__)
else:
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, TensorBoard
    print('\x1b[6;30;44m' + 'Currently importing callbacks from TensorFlow version:' + '\x1b[0m', tf.__version__)


# import keras
from tensorflow import keras
from keras import optimizers, losses


import gc
import warnings


from numpy import inf
from keras  import backend as K
# from keras.preprocessing.image import  ImageDataGenerator
from scipy.spatial.distance import directed_hausdorff, chebyshev
# import horovod.keras as hvd

# force data format to "channels first"
# keras.backend.set_image_data_format('channels_first')
# from from tensorflow.keras.layers import concatenate
# keras.utils import multi_gpu_model
# from tensorflow.python. import multi_gpu_model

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

def build_and_compile_models(settings, img_rows, img_cols, latent_dim):

    if not os.path.exists(os.path.join(settings['model_saved_paths'],
                                       settings['modelname'])):
        os.mkdir(os.path.join(settings['model_saved_paths'],
                              settings['modelname']))
    if not os.path.exists(os.path.join(settings['model_saved_paths'],
                                       settings['modelname'], 'models')):
        os.mkdir(os.path.join(settings['model_saved_paths'],
                              settings['modelname'], 'models'))
    if settings['debug']:
        if not os.path.exists(os.path.join(settings['model_saved_paths'],
                                           settings['modelname'],
                                           '.train')):
            os.mkdir(os.path.join(settings['model_saved_paths'],
                                  settings['modelname'],
                                  '.train'))
    # settings['URCM'] = (traintest_config.get('nets', 'URCM'))
    # settings['UUCM'] = (traintest_config.get('nets', 'UUCM'))
    # settings['UWCM'] = (traintest_config.get('nets', 'UWCM'))
    # settings['GRCM'] = (traintest_config.get('nets', 'GRCM'))
    # settings['GUCM'] = (traintest_config.get('nets', 'GUCM'))
    # settings['GWCM'] = (traintest_config.get('nets', 'GWCM'))
    # settings['RCON'] = (traintest_config.get('nets', 'RCON'))

    if settings['rsegm']:

        model, encoder, decoder = get_network_Gaussian_segmentation(img_rows, img_cols, latent_dim)
        # model = multi_gpu_model(model, gpus=settings['gpu_number'])
        strategy = tf.distribute.MirroredStrategy()
        def PSNR_RCON(y_true, y_pred):
            tmp = K.mean(K.square(y_pred - y_true))
            if tmp <= 0:
                 return - 10.0 * tf.math.log(1e-8) / K.log(10.0)
            else:
                return - 10.0 * tf.math.log(tmp) / K.log(10.0)


        def compute_loss_RCON(y_true, y_pred):

            h = tf.keras.losses.Huber()
            Huber = h(y_true, y_pred)
            con = concatenated_loss(y_true, y_pred)

            def __int_shape(x, back):
                return K.int_shape(x) if back == 'tensorflow' else K.shape(x)
            def _preprocess_padding(padding):
                if padding == 'same':
                    padding = 'SAME'
                elif padding == 'valid':
                    padding = 'VALID'
                else:
                    raise ValueError('Invalid padding:', padding)

                return padding

            def extract_image_patches(x, ksizes, ssizes, padding='same',data_format='channels_last'):

                kernel = [1, ksizes[0], ksizes[1], 1]
                strides = [1, ssizes[0], ssizes[1], 1]
                padding = _preprocess_padding(padding)
                if data_format == 'channels_first':
                    x = K.permute_dimensions(x, (0, 2, 3, 1))
                bs_i, w_i, h_i, ch_i = K.int_shape(x)
                # patches = tf.image.extract_patches(x, kernel, strides, [1, 1, 1, 1], padding)
                patches = tf.image.extract_patches(images=x,
                                                   sizes=kernel,
                                                   strides=strides,
                                                   rates=[1, 1, 1, 1],
                                                   padding=padding)
                bs, w, h, ch = K.int_shape(patches)
                reshaped = tf.reshape(patches, [-1, w, h, tf.math.floordiv(ch, ch_i), ch_i])
                # tf.math.floordiv(
                #     x, y, name=None
                # )
                final_shape = [-1, w, h, ch_i, ksizes[0], ksizes[1]]
                patches = tf.reshape(tf.transpose(reshaped, [0, 1, 2, 4, 3]), final_shape)
                if data_format == 'channels_last':
                    patches = K.permute_dimensions(patches, [0, 1, 2, 4, 5, 3])
                return patches

            kernel_size = 11
            max_value = 1.0
            k1 = 0.01
            k2 = 0.03

            c1 = (k1 * max_value) ** 2
            c2 = (k2 * max_value) ** 2
            dim_ordering = K.image_data_format()
            backend = K.backend()
            kernel = [kernel_size, kernel_size]
            y_true_s = K.reshape(y_true, [-1] + list(__int_shape(y_pred, backend)[1:]))
            y_pred_s = K.reshape(y_pred, [-1] + list(__int_shape(y_pred, backend)[1:]))

            patches_pred = extract_image_patches(y_pred_s, kernel, kernel, 'valid',
                                                 dim_ordering)

            patches_true = extract_image_patches(y_true_s, kernel, kernel, 'valid',
                                                 dim_ordering)

            # Reshape to get the var in the cells
            bs, w, h, c1, c2, c3 = __int_shape(patches_pred, backend)
            patches_pred = K.reshape(patches_pred, [-1, w, h, c1 * c2 * c3])
            patches_true = K.reshape(patches_true, [-1, w, h, c1 * c2 * c3])
            # Get mean
            u_true = K.mean(patches_true, axis=-1)
            u_pred = K.mean(patches_pred, axis=-1)
            # Get variance
            var_true = K.var(patches_true, axis=-1)
            var_pred = K.var(patches_pred, axis=-1)
            # Get std dev
            covar_true_pred = K.mean(patches_true * patches_pred, axis=-1) - u_true * u_pred

            ssim = (2 * u_true * u_pred + c1) * (2 * covar_true_pred + c2)
            denom = ((K.square(u_true) + K.square(u_pred) + c1) * (var_pred + var_true + c2))
            # ssim /= denom  # no need for clipping, c1 and c2 make the denom non-zero
            ssim = tf.math.divide_no_nan(ssim, denom)
            ssim2_loss = K.mean((1.0 - ssim) / 2.0)

            neg_y_true = 1 - y_true
            neg_y_pred = 1 - y_pred

            tp = K.sum(y_true * y_pred)
            fn = K.sum(y_true * neg_y_pred)


            fp = K.sum(neg_y_true * y_pred)
            tn = K.sum(neg_y_true * neg_y_pred)
            mult1 = tp * tn
            mult2 = fp * fn
            sum1 = fp + tp
            sum2 = tp + fn
            sum3 = tn + fp
            sum4 = tn + fn

            # mcc = (mult1 - mult2) / tf.math.sqrt(sum1 * sum2 * sum3 * sum4)
            mcc = tf.math.divide_no_nan((mult1 - mult2), tf.math.sqrt(sum1 * sum2 * sum3 * sum4))

            mat_loos = K.abs(1 - mcc)
            smooth = 1.
            # Flatten
            y_true_fx = tf.reshape(y_true, [-1])
            y_pred_fx = tf.reshape(y_pred, [-1])
            intersection = tf.reduce_sum(y_true_fx * y_pred_fx)
            # score = (2. * intersection + smooth) / (tf.reduce_sum(y_true_fx) + tf.reduce_sum(y_pred_fx) + smooth)
            score = tf.math.divide_no_nan((2. * intersection + smooth), (tf.reduce_sum(y_true_fx) + tf.reduce_sum(y_pred_fx) + smooth))
            score = 1 - score



            y_pred = tf.convert_to_tensor(y_pred)

            y_true = tf.cast(y_true, y_pred.dtype)


            y_error = y_pred - y_true

            y_comp = tf.math.multiply(y_error, y_true) + tf.math.multiply((1-y_error),  y_pred)


            l1_loss = tf.reduce_sum(math_ops.abs(y_pred - y_true), axis=-1)
            # l1_loss_sum = tf.reduce_sum(math_ops.abs(y_pred - y_true), axis=-1)
            l1_lossx = tf.reduce_sum(math_ops.abs(1 - y_error), axis=-1)
            l1_lossx = 1 - l1_lossx


            l1_loss_1 = tf.reduce_sum(math_ops.abs(y_pred[:,:,:,0] - y_true[:,:,:,0]))
            l1_loss_2 = tf.reduce_sum(math_ops.abs(y_pred[:,:,:,1] - y_true[:,:,:,1]))
            l1_loss_3 = tf.reduce_sum(math_ops.abs(y_pred[:,:,:,2] - y_true[:,:,:,2]))

            l1_loss_4 = tf.reduce_sum(math_ops.abs(y_pred[:, :, :, 3] - y_true[:, :, :, 3]))
            l1_loss_5 = tf.reduce_sum(math_ops.abs(y_pred[:, :, :, 4] - y_true[:, :, :, 4]))
            l1_loss_6 = tf.reduce_sum(math_ops.abs(y_pred[:, :, :, 5] - y_true[:, :, :, 5]))
            # mask = tf.math.multiply(y_error, y_true)
            mask = math_ops.abs(y_error)
            tmp = math_ops.abs(1 - y_error)

            # masked = tf.math.multiply(y_true, tmp)
            masked = tf.math.multiply(y_true, tmp)
            z_mean1, z_log_var1, z1 = encoder([masked, mask])
            kl_loss1 = 1 + z_log_var1 - K.square(z_mean1) - K.exp(z_log_var1)
            kl_loss1 = K.sum(kl_loss1, axis=-1)
            kl_loss1 *= -0.5
            kl_loss1 = K.mean(kl_loss1)

            # z_mean2, z_log_var2, z2 = encoder([masked[:, :, :, 3:6], mask[:, :, :, 3:6]])
            # kl_loss2 = 1 + z_log_var2 - K.square(z_mean2) - K.exp(z_log_var2)
            # kl_loss2 = K.sum(kl_loss2, axis=-1)
            # kl_loss2 *= -0.5
            # kl_loss2 = K.mean(kl_loss2)


            # return l1_loss + l1_lossx + l1_loss_1 + l1_loss_2 + l1_loss_3 + ssim2_loss + Huber + kl_loss + con
            return l1_loss + l1_lossx + l1_loss_1 + l1_loss_2 + l1_loss_3 + \
                l1_loss_4 + l1_loss_5 + l1_loss_6 + Huber + kl_loss1 + con


        optimizer = keras.optimizers.RMSprop(learning_rate=0.0001, clipvalue=1.0, clipnorm=1.0)
        print('\x1b[6;30;45m' + '              ' + '\x1b[0m')
        print('\x1b[6;30;45m' + 'Optimizer  is:' + '\x1b[0m')
        print(optimizer)
        print('\x1b[6;30;45m' + '              ' + '\x1b[0m')

        # ................better optimizer............

        weight_decay = 0.0001
        learning_rate = 0.0001


        model.compile(
                # optimizer=Adam(lr=0.0002, clipvalue=0.5, clipnorm=0.5),
                # optimizer=Adam(lr=1e-4),
                optimizer=optimizer,
                # optimizer=keras.optimizers.experimental.AdamW(
                # learning_rate=learning_rate, weight_decay=weight_decay
                #         ),
                loss=compute_loss_RCON,
                # loss=keras.losses.mean_absolute_error,
                metrics=[PSNR_RCON]
            )

    try:
        model = tf.keras.utils.multi_gpu_model(model, cpu_relocation=True)
        print("Training model using multiple GPUs..")
    except:
        print("Training model using single GPU or CPU..")

    net_model_1 = 'model_1'
    net_weights_1 = os.path.join(settings['model_saved_paths'],
                                settings['modelname'],
                                'models', net_model_1 + '.hdf5')

    network1 = {}
    network1['model'] = model
    network1['weights'] = net_weights_1
    network1['history'] = None
    network1['special_name_1'] = net_model_1



    if settings['load_weights'] is True:
        print("> CNN: loading weights from", settings['modelname'], 'configuration')
        print(net_weights_1)

        network1['model'].load_weights(net_weights_1, by_name=True)


    return network1


THIS_PATH = os.path.split(os.path.realpath(__file__))[0]
Image_save = THIS_PATH + '/VAE_temporary_image_outputs/img_{}_epoch_{}.png'


def image_out_epoch(model, epoch, test_generator, settings):

    if settings['rsegm']:
        print('\x1b[6;30;41m' + "Testing retina model-Gaussian, epoch[{}]".format(epoch + 1) + '\x1b[0m')
        test_data = next(test_generator)
        (masked, mask), lbl_t = test_data
        # next_noisy_images1 = initial_noise[:, :, :, :3]
        # # next_noisy_images2 = initial_noise[:, :, :, 3:6]
        msk1 = masked[:, :, :, :3]
        msk2 = masked[:, :, :, 3:6]
        lbl1 = lbl_t[:, :, :, :3]
        lbl2 = lbl_t[:, :, :, 3:6]
        # [masked, mask], lbl
        prd_t = model.predict([masked, mask])
        pred_img1 = prd_t[:, :, :, :3]
        pred_img2 = prd_t[:, :, :, 3:6]


        # Clear current output and display test_done images
        for i in range(len(lbl1)):
            _, axes = plt.subplots(3, 2, figsize=(40, 80))
            axes[0][0].imshow(msk1[i, :, :, :])
            axes[1][0].imshow(lbl1[i, :, :, :])
            axes[1][1].imshow(pred_img1[i, :, :, :])
            axes[0][0].set_title('Original Image', fontsize=80)
            axes[1][0].set_title('Binary Label', fontsize=80)
            axes[1][1].set_title('Predicted Segmentation', fontsize=80)

            gray = lambda rgb : np.dot(rgb[... , :3], [0.299 , 0.587, 0.114])
            gray = gray(msk2[i, :, :, :])
            axes[0][1].imshow(gray, cmap=plt.get_cmap(name='gray'))
            axes[2][0].imshow(lbl2[i, :, :, :])
            axes[2][1].imshow(pred_img2[i, :, :, :])
            axes[0][1].set_title('Original Image/gray', fontsize=80)
            axes[2][0].set_title('Vein Label', fontsize=80)
            axes[2][1].set_title('Predicted Segmentation', fontsize=80)

            # axes[3][0].imshow(lbl3[i, :, :, :])
            # axes[3][1].imshow(pred_img3[i, :, :, :])
            # axes[3][0].set_title('Vein Label', fontsize=80)
            # axes[3][1].set_title('Predicted Segmentation', fontsize=80)


            plt.savefig(Image_save.format(i, epoch + 1))
            plt.close()


def train_model_all(train_model, train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID, settings):


    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.1, patience=2000, verbose=1,
        mode='auto', min_delta=0.001, cooldown=0, min_lr=0)
    if test_generator is not None:
        train_model['model'].fit(
            train_generator,
            steps_per_epoch=STEP_SIZE_TRAIN,
            validation_data=val_generator,
            validation_steps=STEP_SIZE_VALID,
            # steps_per_epoch=1,
            # validation_data=val_generator,
            # validation_steps=1,
            epochs=settings['max_epochs'],
            verbose=1,
            callbacks=[reduce_lr, TensorBoard(log_dir='./tensorboardlogs', histogram_freq=0,
                                              write_graph=True,  write_images=True),
                       ModelCheckpoint(
                           train_model['weights'],
                           monitor='val_loss',
                           save_best_only=True,
                           save_weights_only=True
                       ),
                       LambdaCallback(
                           on_epoch_end=lambda epoch, logs: image_out_epoch(train_model['model'], epoch, test_generator, settings)
                       )
                       ])

    else:
        train_model['model'].fit(
            train_generator,
            steps_per_epoch=STEP_SIZE_TRAIN,
            validation_data=val_generator,
            validation_steps=STEP_SIZE_VALID,
            # steps_per_epoch=1,
            # validation_data=val_generator,
            # validation_steps=1,
            epochs=settings['max_epochs'],
            verbose=1,
            callbacks=[reduce_lr, TensorBoard(log_dir='./tensorboardlogs', histogram_freq=0,
                                              write_graph=True,  write_images=True),
                       ModelCheckpoint(
                           train_model['weights'],
                           monitor='val_loss',
                           save_best_only=True,
                           save_weights_only=True
                       )
                       ])

    return train_model

