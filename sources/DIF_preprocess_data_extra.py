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


import nibabel as nib
import numpy as np
import os
import shutil
# import gc
# import signal
# from copy import deepcopy
# from keras.preprocessing.image import ImageDataGenerator
# # from keras.callbacks import TensorBoard, ModelCheckpoint, LambdaCallback
# # import matplotlib.pyplot as plt
# #
# # import matplotlib.image as mpimg
# # from random import randint, seed
# # import numpy as np
# # import tensorflow.keras.backend as K
#
# # from sources.DIF_get_settings import TrainandTest_settings
import cv2
import tensorflow as tf
import configparser

CEND = '\33[0m'
CBOLD = '\33[1m'
CITALIC = '\33[3m'
CURL = '\33[4m'
CBLINK = '\33[5m'
CBLINK2 = '\33[6m'
CSELECTED = '\33[7m'

CBLACK = '\33[30m'
CRED = '\33[31m'
CGREEN = '\33[32m'
CYELLOW = '\33[33m'
CBLUE = '\33[34m'
CVIOLET = '\33[35m'
CBEIGE = '\33[36m'
CWHITE = '\33[37m'

CBLACKBG = '\33[40m'
CREDBG = '\33[41m'
CGREENBG = '\33[42m'
CYELLOWBG = '\33[43m'
CBLUEBG = '\33[44m'
CVIOLETBG = '\33[45m'
CBEIGEBG = '\33[46m'
CWHITEBG = '\33[47m'

CGREY = '\33[90m'
CRED2 = '\33[91m'
CGREEN2 = '\33[92m'
CYELLOW2 = '\33[93m'
CBLUE2 = '\33[94m'
CVIOLET2 = '\33[95m'
CBEIGE2 = '\33[96m'
CWHITE2 = '\33[97m'

CGREYBG = '\33[100m'
CREDBG2 = '\33[101m'
CGREENBG2 = '\33[102m'
CYELLOWBG2 = '\33[103m'
CBLUEBG2 = '\33[104m'
CVIOLETBG2 = '\33[105m'
CBEIGEBG2 = '\33[106m'
CWHITEBG2 = '\33[107m'

THIS_PATH = os.path.split(os.path.realpath(__file__))[0]
Image_p = THIS_PATH + '/nozero.png'

data_gen_args = dict(rescale=1. / 256)
mask_gen_args = dict()
# options = tf.data.Options()
# options.experimental_distribute.auto_shard_policy = tf.data.experimental.AutoShardPolicy.OFF
# dataset = dataset.with_options(options)


def M_normalize(img, mask=None):
    img_data = img.get_data()
    if mask is not None and not isinstance(mask, str):
        mask_data = mask.get_data()
    elif mask == 'nomask':
        mask_data = img_data == img_data
    else:
        mask_data = img_data > img_data.mean()
    logical_mask = mask_data == 1  # force the mask to be logical type
    mean = img_data[logical_mask].mean()
    std = img_data[logical_mask].std()
    normalized = nib.Nifti1Image((img_data - mean) / std, img.affine, img.header)
    return normalized


def flatten_this(l):
    return flatten_this(l[0]) + (flatten_this(l[1:]) if len(l) > 1 else []) if type(l) is list else [l]


def convertor(base_path):
    # base_path = "/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_Diffusion/diffusion_example/image/"
    # new_path = "/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_Diffusion/TRAN_VALID/IMAGES/data/"

    tmp = os.path.normpath(os.path.join(base_path, 'temp'))

    try:
        # os.rmdir(os.path.join(current_folder,  'tmp'))
        if os.path.exists(tmp) is True:
            shutil.rmtree(tmp)
            os.mkdir(tmp)
            # print("tmp folder is created for training!")
        else:
            os.mkdir(tmp)
    except:
        print("I can not create data folder")

    new_path = base_path + '/temp/'
    # print('new_path -->',  new_path)
    base_path = base_path + '/data/'
    # print('base_path -->', base_path)
    for infile in os.listdir(base_path):
        # print("file : " + infile)
        read = cv2.imread(base_path + infile)
        outfile = infile.split('.')[0] + '.jpg'
        cv2.imwrite(new_path + outfile, read, [int(cv2.IMWRITE_JPEG_QUALITY), 200])





def get_set_input_images_gpu(settings, strategy):
    # TRAIN_DIR1 = settings['training_folder1'] + '/data/'
    # TRAIN_DIR2 = settings['training_folder2'] + '/data/'
    # TRAIN_DIR3 = settings['training_folder2'] + '/data/'
    dataset_repetitions = settings['dataset_repetitions']
    # process_path = settings['process_path']
    batch_size = settings['batch_size']
    image_size = settings['image_size']


    def decode_img(img):
        # Convert the compressed string to a 3D uint8 tensor
        img = tf.io.decode_jpeg(img, channels=3)
        # Resize the image to the desired size
        # return tf.image.resize(img, [image_size, image_size])
        image = tf.image.resize(img, size=[image_size, image_size], antialias=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)

    def process_path(file_path):
        # label = get_label(file_path)
        # Load the raw data from the file as a string
        img = tf.io.read_file(file_path)
        img = decode_img(img)
        return img

    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath)]
        input_files = [f for f in filenames if
                       any(filetype in f.lower() for filetype in ['.jpeg', 'jpg', '.png', '.data'])]
        # print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    convertor(settings['inference_folder'])
    TRAIN_DIR1 = settings['inference_folder'] + '/temp/'
    image_count1 = print_info(TRAIN_DIR1, 'training data')
    img_size1 = int(image_count1)
    # print("val_size", val_size1)
    train_dataset1 = tf.data.Dataset.list_files(
        str(TRAIN_DIR1 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset1 = train_dataset1.take(img_size1)
    # val_dataset1 = train_dataset1.take(val_size1)

    train_dataset1 = train_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset1 = train_dataset1.cache().batch(1, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    train_dataset1 = strategy.experimental_distribute_dataset(train_dataset1)

    def replica_fn(input):
        return list(iter(input))

    xtran1 = []
    for x in train_dataset1:
        xtran1.append(strategy.run(replica_fn, args=(x,)))


    return xtran1


def preprocess_run_gpu(settings, strategy):
     # = os.path.split(os.path.realpath(__file__))[0]
    # train_frames_datagen = ImageDataGenerator(**data_gen_args)
    # train_masks_datagen = ImageDataGenerator(**mask_gen_args)
    # traintest_config = configparser.SafeConfigParser()
    # traintest_config.read(os.path.join(root_PATH, 'config', 'configuration_diffusion.cfg'))
    #
    # image_size = TrainandTest_settings_imagesize(traintest_config)

    return get_set_input_images_gpu(settings, strategy)



def get_set_input_images(settings):

    # TRAIN_DIR1 = settings['training_folder1'] + '/data/'
    # TRAIN_DIR2 = settings['training_folder2'] + '/data/'
    # TRAIN_DIR3 = settings['training_folder2'] + '/data/'
    dataset_repetitions = settings['dataset_repetitions']
    # process_path = settings['process_path']
    batch_size = settings['batch_size']
    image_size = settings['image_size']


    def decode_img(img):
        # Convert the compressed string to a 3D uint8 tensor
        img = tf.io.decode_jpeg(img, channels=3)
        # Resize the image to the desired size
        # return tf.image.resize(img, [image_size, image_size])
        image = tf.image.resize(img, size=[image_size, image_size], antialias=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)

    def process_path(file_path):
        # label = get_label(file_path)
        # Load the raw data from the file as a string
        img = tf.io.read_file(file_path)
        img = decode_img(img)
        return img

    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath)]
        input_files = [f for f in filenames if
                       any(filetype in f.lower() for filetype in ['.jpeg', 'jpg', '.png', '.data'])]
        # print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    # convertor(settings['inference_folder_gt'])
    # INF_DIR1 = settings['inference_folder_gt'] + '/temp/'
    # image_count1 = print_info(INF_DIR1, 'training data')
    # train_size1 = int(image_count1)
    # # print("val_size", val_size1)
    # train_dataset1 = tf.data.Dataset.list_files(
    #     str(INF_DIR1 + '*'), shuffle=False)
    # # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)
    #
    # train_dataset1 = train_dataset1.take(train_size1)
    # # val_dataset1 = train_dataset1.take(val_size1)
    #
    # train_dataset1 = train_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # train_dataset1 = train_dataset1.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)
    #
    # # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    # #     buffer_size=tf.data.AUTOTUNE)
    #
    # xtran1 = list(train_dataset1.as_numpy_iterator())


    convertor(settings['inference_folder_bin'])
    INF_DIR2 = settings['inference_folder_bin'] + '/temp/'
    image_count2 = print_info(INF_DIR2, 'training data')
    train_size2 = int(image_count2)
    # print("val_size", val_size1)
    train_dataset2 = tf.data.Dataset.list_files(
        str(INF_DIR2 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset2 = train_dataset2.take(train_size2)
    # val_dataset1 = train_dataset1.take(val_size1)

    train_dataset2 = train_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset2 = train_dataset2.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)

    xtran2 = list(train_dataset2.as_numpy_iterator())



    convertor(settings['inference_folder_rnd'])
    INF_DIR3 = settings['inference_folder_rnd'] + '/temp/'
    image_count3 = print_info(INF_DIR3, 'training data')
    train_size3 = int(image_count3)
    # print("val_size", val_size1)
    train_dataset3 = tf.data.Dataset.list_files(
        str(INF_DIR3 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset3 = train_dataset3.take(train_size3)
    # val_dataset1 = train_dataset1.take(val_size1)

    train_dataset3 = train_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset3 = train_dataset3.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)

    xtran3 = list(train_dataset3.as_numpy_iterator())




    return  xtran2, xtran3


def preprocess_run(settings):
     # = os.path.split(os.path.realpath(__file__))[0]
    # train_frames_datagen = ImageDataGenerator(**data_gen_args)
    # train_masks_datagen = ImageDataGenerator(**mask_gen_args)
    # traintest_config = configparser.SafeConfigParser()
    # traintest_config.read(os.path.join(root_PATH, 'config', 'configuration_diffusion.cfg'))
    #
    # image_size = TrainandTest_settings_imagesize(traintest_config)

    return get_set_input_images(settings)








def get_set_input_images_inf(settings):
    # TRAIN_DIR1 = settings['training_folder1'] + '/data/'
    # TRAIN_DIR2 = settings['training_folder2'] + '/data/'
    # TRAIN_DIR3 = settings['training_folder2'] + '/data/'
    dataset_repetitions = settings['dataset_repetitions']
    # process_path = settings['process_path']
    batch_size = settings['batch_size']
    image_size = settings['image_size']


    def decode_img(img):
        # Convert the compressed string to a 3D uint8 tensor
        img = tf.io.decode_jpeg(img, channels=3)
        # Resize the image to the desired size
        # return tf.image.resize(img, [image_size, image_size])
        image = tf.image.resize(img, size=[image_size, image_size], antialias=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)

    def process_path(file_path):
        # label = get_label(file_path)
        # Load the raw data from the file as a string
        img = tf.io.read_file(file_path)
        img = decode_img(img)
        return img

    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath)]
        input_files = [f for f in filenames if
                       any(filetype in f.lower() for filetype in ['.jpeg', 'jpg', '.png', '.data'])]
        # print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    # convertor(settings['inference_folder_gt'])
    # INF_DIR1 = settings['inference_folder_gt'] + '/temp/'
    # image_count1 = print_info(INF_DIR1, 'training data')
    # train_size1 = int(image_count1)
    # # print("val_size", val_size1)
    # train_dataset1 = tf.data.Dataset.list_files(
    #     str(INF_DIR1 + '*'), shuffle=False)
    # # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)
    #
    # train_dataset1 = train_dataset1.take(train_size1)
    # # val_dataset1 = train_dataset1.take(val_size1)
    #
    # train_dataset1 = train_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # train_dataset1 = train_dataset1.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)
    #
    # # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    # #     buffer_size=tf.data.AUTOTUNE)
    #
    # xtran1 = list(train_dataset1.as_numpy_iterator())


    convertor(settings['inference_folder_bin'])
    INF_DIR2 = settings['inference_folder_bin'] + '/temp/'
    image_count2 = print_info(INF_DIR2, 'training data')
    train_size2 = int(image_count2)
    # print("val_size", val_size1)
    train_dataset2 = tf.data.Dataset.list_files(
        str(INF_DIR2 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset2 = train_dataset2.take(train_size2)
    # val_dataset1 = train_dataset1.take(val_size1)

    train_dataset2 = train_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset2 = train_dataset2.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)

    xtran2 = list(train_dataset2.as_numpy_iterator())



    convertor(settings['inference_folder_rnd'])
    INF_DIR3 = settings['inference_folder_rnd'] + '/temp/'
    image_count3 = print_info(INF_DIR3, 'training data')
    train_size3 = int(image_count3)
    # print("val_size", val_size1)
    train_dataset3 = tf.data.Dataset.list_files(
        str(INF_DIR3 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset3 = train_dataset3.take(train_size3)
    # val_dataset1 = train_dataset1.take(val_size1)

    train_dataset3 = train_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset3 = train_dataset3.cache().repeat(1).batch(1, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    # val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
    #     buffer_size=tf.data.AUTOTUNE)

    xtran3 = list(train_dataset3.as_numpy_iterator())




    return xtran2, xtran3


def preprocess_run_inf(settings):
     # = os.path.split(os.path.realpath(__file__))[0]
    # train_frames_datagen = ImageDataGenerator(**data_gen_args)
    # train_masks_datagen = ImageDataGenerator(**mask_gen_args)
    # traintest_config = configparser.SafeConfigParser()
    # traintest_config.read(os.path.join(root_PATH, 'config', 'configuration_diffusion.cfg'))
    #
    # image_size = TrainandTest_settings_imagesize(traintest_config)

    return get_set_input_images_inf(settings)









def get_set_input_images_gpu_ext(settings, strategy):
    # TRAIN_DIR1 = settings['training_folder1'] + '/data/'
    # TRAIN_DIR2 = settings['training_folder2'] + '/data/'
    # TRAIN_DIR3 = settings['training_folder2'] + '/data/'
    dataset_repetitions = settings['dataset_repetitions']
    # process_path = settings['process_path']
    batch_size = settings['batch_size']
    image_size = settings['image_size']


    def decode_img(img):
        # Convert the compressed string to a 3D uint8 tensor
        img = tf.io.decode_jpeg(img, channels=3)
        # Resize the image to the desired size
        # return tf.image.resize(img, [image_size, image_size])
        image = tf.image.resize(img, size=[image_size, image_size], antialias=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)

    def process_path(file_path):
        # label = get_label(file_path)
        # Load the raw data from the file as a string
        img = tf.io.read_file(file_path)
        img = decode_img(img)
        return img

    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath)]
        input_files = [f for f in filenames if
                       any(filetype in f.lower() for filetype in ['.jpeg', 'jpg', '.png', '.data'])]
        print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    convertor(settings['training_folder'])
    TRAIN_DIR1 = settings['training_folder'] + '/temp/'
    image_count1 = print_info(TRAIN_DIR1, 'training data')
    val_size1 = int(image_count1 * 0.2)
    print("val_size", val_size1)
    train_dataset1 = tf.data.Dataset.list_files(
        str(TRAIN_DIR1 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset1 = train_dataset1.skip(val_size1)
    val_dataset1 = train_dataset1.take(val_size1)

    train_dataset1 = train_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset1 = train_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)
    # train_dataset1 = train_dataset1.with_options(options)
    # val_dataset1 = val_dataset1.with_options(options)

    train_dataset1 = strategy.experimental_distribute_dataset(train_dataset1)
    val_dataset1 = strategy.experimental_distribute_dataset(val_dataset1)
    # print('train_dataset1 >>>>>>>>>>>>>>>>>.', train_dataset1)
    # @tf.function
    def replica_fn(input):
        return list(iter(input))

    xtran1 = []
    xval1 = []
    for x in train_dataset1:
        xtran1.append(strategy.run(replica_fn, args=(x,)))
        # xtran1.append(list(iter(x)))
    for x in  val_dataset1:
        xval1.append(strategy.run(replica_fn, args=(x,)))
        # xval1.append(list(iter(x)))
    # print(' xtran1<<<<<<<<<<<<',  xtran1)


    # xval1 = list(val_dataset1.as_numpy_iterator())

    convertor(settings['training_label1'])
    TRAIN_DIR2 = settings['training_label1'] + '/temp/'
    image_count2 = print_info(TRAIN_DIR2, 'training data')
    val_size2 = int(image_count2 * 0.2)

    train_dataset2 = tf.data.Dataset.list_files(
        str(TRAIN_DIR2 + '*'), shuffle=False)
    # train_dataset2 = train_dataset2.shuffle(image_count2, reshuffle_each_iteration=False)

    train_dataset2 = train_dataset2.skip(val_size2)
    val_dataset2 = train_dataset2.take(val_size2)

    train_dataset2 = train_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset2 = train_dataset2.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset2 = val_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset2 = val_dataset2.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # print("val_size1", val_size1)
    # print("val_size2", val_size2)
    # train_dataset2 = train_dataset2.with_options(options)
    # val_dataset2 = val_dataset2.with_options(options)
    train_dataset2 = strategy.experimental_distribute_dataset(train_dataset2)
    val_dataset2 = strategy.experimental_distribute_dataset(val_dataset2)
    xtran2 = []
    xval2 = []
    for x in train_dataset2:
        xtran2.append(strategy.run(replica_fn, args=(x,)))
        # xtran1.append(list(iter(x)))
    for x in  val_dataset2:
        xval2.append(strategy.run(replica_fn, args=(x,)))

    # xtran2 = list(train_dataset2.as_numpy_iterator())
    # xval2 = list(val_dataset2.as_numpy_iterator())

    convertor(settings['training_label2'])
    TRAIN_DIR3 = settings['training_label2'] + '/temp/'
    image_count3 = print_info(TRAIN_DIR3, 'training data')
    val_size3 = int(image_count3 * 0.2)

    train_dataset3 = tf.data.Dataset.list_files(
        str(TRAIN_DIR3 + '*'), shuffle=False)
    # train_dataset2 = train_dataset2.shuffle(image_count2, reshuffle_each_iteration=False)

    train_dataset3 = train_dataset3.skip(val_size3)
    val_dataset3 = train_dataset3.take(val_size3)

    train_dataset3 = train_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset3 = train_dataset3.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset3 = val_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset3 = val_dataset3.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # print("val_size1", val_size1)
    # print("val_size2", val_size2)
    # train_dataset3 = train_dataset3.with_options(options)
    # val_dataset3 = val_dataset3.with_options(options)
    train_dataset3 = strategy.experimental_distribute_dataset(train_dataset3)
    val_dataset3 = strategy.experimental_distribute_dataset(val_dataset3)
    xtran3 = []
    xval3 = []
    # for x in train_dataset3:
    #     xtran3.append(list(iter(x)))
    # for x in  val_dataset3:
    #     xval3.append(list(iter(x)))
    for x in train_dataset3:
        xtran3.append(strategy.run(replica_fn, args=(x,)))
        # xtran1.append(list(iter(x)))
    for x in val_dataset3:
        xval3.append(strategy.run(replica_fn, args=(x,)))
    # xtran3 = list(train_dataset3.as_numpy_iterator())
    # xval3 = list(val_dataset3.as_numpy_iterator())

    # trd1 = print_info(TRAIN_DIR1, 'training data1')
    # trd2 = print_info(TRAIN_DIR2, 'training data2')
    # trd3 = print_info(TRAIN_DIR3, 'training data3')
    STEP_SIZE_TRAIN = int(np.array(xtran1).shape[0])
    STEP_SIZE_VALID = int(np.array(xval1).shape[0])

    return xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID


def preprocess_run_gpu_ext(settings, strategy):
     # = os.path.split(os.path.realpath(__file__))[0]
    # train_frames_datagen = ImageDataGenerator(**data_gen_args)
    # train_masks_datagen = ImageDataGenerator(**mask_gen_args)
    # traintest_config = configparser.SafeConfigParser()
    # traintest_config.read(os.path.join(root_PATH, 'config', 'configuration_diffusion.cfg'))
    #
    # image_size = TrainandTest_settings_imagesize(traintest_config)

    return get_set_input_images_gpu_ext(settings, strategy)








def get_set_input_images_ext(settings):
    # TRAIN_DIR1 = settings['training_folder1'] + '/data/'
    # TRAIN_DIR2 = settings['training_folder2'] + '/data/'
    # TRAIN_DIR3 = settings['training_folder2'] + '/data/'
    dataset_repetitions = settings['dataset_repetitions']
    # process_path = settings['process_path']
    batch_size = settings['batch_size']
    image_size = settings['image_size']


    def decode_img(img):
        # Convert the compressed string to a 3D uint8 tensor
        img = tf.io.decode_jpeg(img, channels=3)
        # Resize the image to the desired size
        # return tf.image.resize(img, [image_size, image_size])
        image = tf.image.resize(img, size=[image_size, image_size], antialias=True)
        return tf.clip_by_value(image / 255.0, 0.0, 1.0)

    def process_path(file_path):
        # label = get_label(file_path)
        # Load the raw data from the file as a string
        img = tf.io.read_file(file_path)
        img = decode_img(img)
        return img

    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath)]
        input_files = [f for f in filenames if
                       any(filetype in f.lower() for filetype in ['.jpeg', 'jpg', '.png', '.data'])]
        print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    convertor(settings['training_folder'])
    TRAIN_DIR1 = settings['training_folder'] + '/temp/'
    image_count1 = print_info(TRAIN_DIR1, 'training data')
    val_size1 = int(image_count1 * 0.2)
    print("val_size", val_size1)
    train_dataset1 = tf.data.Dataset.list_files(
        str(TRAIN_DIR1 + '*'), shuffle=False)
    # train_dataset1 = train_dataset1.shuffle(image_count1, reshuffle_each_iteration=False)

    train_dataset1 = train_dataset1.skip(val_size1)
    val_dataset1 = train_dataset1.take(val_size1)

    train_dataset1 = train_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset1 = train_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset1 = val_dataset1.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset1 = val_dataset1.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    xtran1 = list(train_dataset1.as_numpy_iterator())
    xval1 = list(val_dataset1.as_numpy_iterator())

    convertor(settings['training_label1'])
    TRAIN_DIR2 = settings['training_label1'] + '/temp/'
    image_count2 = print_info(TRAIN_DIR2, 'training data')
    val_size2 = int(image_count2 * 0.2)

    train_dataset2 = tf.data.Dataset.list_files(
        str(TRAIN_DIR2 + '*'), shuffle=False)
    # train_dataset2 = train_dataset2.shuffle(image_count2, reshuffle_each_iteration=False)

    train_dataset2 = train_dataset2.skip(val_size2)
    val_dataset2 = train_dataset2.take(val_size2)

    train_dataset2 = train_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset2 = train_dataset2.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset2 = val_dataset2.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset2 = val_dataset2.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # print("val_size1", val_size1)
    # print("val_size2", val_size2)

    xtran2 = list(train_dataset2.as_numpy_iterator())
    xval2 = list(val_dataset2.as_numpy_iterator())

    convertor(settings['training_label2'])
    TRAIN_DIR3 = settings['training_label2'] + '/temp/'
    image_count3 = print_info(TRAIN_DIR3, 'training data')
    val_size3 = int(image_count3 * 0.2)

    train_dataset3 = tf.data.Dataset.list_files(
        str(TRAIN_DIR3 + '*'), shuffle=False)
    # train_dataset2 = train_dataset2.shuffle(image_count2, reshuffle_each_iteration=False)

    train_dataset3 = train_dataset3.skip(val_size3)
    val_dataset3 = train_dataset3.take(val_size3)

    train_dataset3 = train_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    train_dataset3 = train_dataset3.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    val_dataset3 = val_dataset3.map(process_path, num_parallel_calls=tf.data.AUTOTUNE)
    val_dataset3 = val_dataset3.cache().repeat(dataset_repetitions).batch(batch_size, drop_remainder=True).prefetch(
        buffer_size=tf.data.AUTOTUNE)

    # print("val_size1", val_size1)
    # print("val_size2", val_size2)

    xtran3 = list(train_dataset3.as_numpy_iterator())
    xval3 = list(val_dataset3.as_numpy_iterator())

    # trd1 = print_info(TRAIN_DIR1, 'training data1')
    # trd2 = print_info(TRAIN_DIR2, 'training data2')
    # trd3 = print_info(TRAIN_DIR3, 'training data3')
    STEP_SIZE_TRAIN = int(np.array(xtran1).shape[0])
    STEP_SIZE_VALID = int(np.array(xval1).shape[0])

    return xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID


def preprocess_run_ext(settings):
     # = os.path.split(os.path.realpath(__file__))[0]
    # train_frames_datagen = ImageDataGenerator(**data_gen_args)
    # train_masks_datagen = ImageDataGenerator(**mask_gen_args)
    # traintest_config = configparser.SafeConfigParser()
    # traintest_config.read(os.path.join(root_PATH, 'config', 'configuration_diffusion.cfg'))
    #
    # image_size = TrainandTest_settings_imagesize(traintest_config)

    return get_set_input_images_ext(settings)