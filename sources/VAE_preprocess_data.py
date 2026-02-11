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


import os
import gc

from copy import deepcopy
from keras.preprocessing.image import ImageDataGenerator
from keras.callbacks import TensorBoard, ModelCheckpoint, LambdaCallback
import matplotlib.pyplot as plt

import matplotlib.image as mpimg
from random import randint, seed
import numpy as np
import tensorflow.keras.backend as K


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

# path="C:\\Users\\sairajesh\\Desktop\\image"
# files=os.listdir(path)
# d=random.choice(files)
THIS_PATH = os.path.split(os.path.realpath(__file__))[0]
Image_p = THIS_PATH + '/nozero.png'

data_gen_args = dict(rescale=1./256)
mask_gen_args = dict()

train_frames_datagen = ImageDataGenerator(**data_gen_args)
train_masks_datagen = ImageDataGenerator(**mask_gen_args)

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

def get_mask(random_seed=None, Subject=None):
    if random_seed:
        seed(random_seed)
    if Subject == 'train':

        return mpimg.imread(Image_p)[:,:,:3]

    if Subject == 'valid':

        return mpimg.imread(Image_p)[:,:,:3]

    if Subject == 'test':

        return mpimg.imread(Image_p)[:,:,:3]

class AugmentingDataGenerator_gaussian(ImageDataGenerator):
    def flow_from_directory(self, directory1, directory2, directory3, subject=None, *args, **kwargs):
        # seed = 1
        seed = 1
        generator1 = super().flow_from_directory(directory1, class_mode=None, seed=seed, *args, **kwargs)
        generator2 = super().flow_from_directory(directory2, class_mode=None, seed=seed, *args, **kwargs)
        generator3 = super().flow_from_directory(directory3, class_mode=None, seed=seed,  *args, **kwargs)
        # generator4 = super().flow_from_directory(directory4, class_mode=None, seed=seed, *args, **kwargs)
        # print('generator', generator)
        while True:

            # Get augmentend image samples
            ori = next(generator1)
            lbl1 = next(generator2)
            lbl2 = next(generator3)
            # lbl3 = next(generator4)
            # print('ori ......', ori.shape)
            # print('lbl ......', lbl.shape)
            # this = ori[0][:,:,0]
            # Get masks for each image sample
            mask = np.stack([
                get_mask(seed, Subject=subject)
                for _ in range(ori.shape[0])], axis=0
            )
            mask = np.concatenate([mask, mask], axis=-1)
            # Apply masks to all image sample
            masked = deepcopy(ori)
            masked = np.concatenate([masked, masked], axis=-1)
            masked[mask==0] = 1
            # masked[mask==0] = np.average(this)
            # Yield ([ori, masl],  ori) training batches
            # print(masked.shape, ori.shape)
            lbt_t = np.concatenate([lbl1, lbl2], axis=-1)
            gc.collect()
            yield [masked, mask], lbt_t


def get_set_input_images_gaussian_train(BATCH_SIZE, settings, img_rows, img_cols):


    TRAIN_DIR = settings['training_folder']
    VAL_DIR = settings['cross_validation_folder']
    TEST_DIR = settings['test_onthefly']

    TRAIN_DIR_l1 = settings['training_label1']
    VAL_DIR_l1 = settings['cross_validation_label1']
    TEST_DIR_l1 = settings['test_onthefly_label1']



    TRAIN_DIR_l3 = settings['training_label2']
    VAL_DIR_l3 = settings['cross_validation_label2']
    TEST_DIR_l3 = settings['test_onthefly_label2']




    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath + '/data')]
        input_files = [f for f in filenames if any(filetype in f.lower() for filetype in ['.jpeg', '.png', '.jpg'])]
        print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    trd = print_info(TRAIN_DIR, 'training data')
    vd = print_info(VAL_DIR, 'validation data')
    td = print_info(TEST_DIR, 'testing data')
    STEP_SIZE_TRAIN = int(trd//BATCH_SIZE)
    STEP_SIZE_VALID = int(vd//BATCH_SIZE)
    train_datagen = AugmentingDataGenerator_gaussian(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        rescale=1./256,
        horizontal_flip=True
    )
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        TRAIN_DIR_l1,
        TRAIN_DIR_l3,
        subject='train',
        target_size=(img_rows, img_cols),
        batch_size=BATCH_SIZE)


    # Create validation generator
    val_datagen = AugmentingDataGenerator_gaussian(rescale=1./256)
    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        VAL_DIR_l1,
        VAL_DIR_l3,
        subject='valid',
        target_size=(img_rows, img_cols),
        batch_size=BATCH_SIZE)

    # Create testing generator
    test_datagen = AugmentingDataGenerator_gaussian(rescale=1./256)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        TEST_DIR_l1,
        TEST_DIR_l3,
        subject='test',
        target_size=(img_rows, img_cols),
        batch_size=BATCH_SIZE)

    return train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID


class AugmentingDataGenerator_gaussian_test(ImageDataGenerator):
    def flow_from_directory(self, directory1, subject=None, *args, **kwargs):
        # seed = 1
        seed = 1
        generator1 = super().flow_from_directory(directory1, class_mode=None, seed=seed, *args, **kwargs)

        # generator4 = super().flow_from_directory(directory4, class_mode=None, seed=seed, *args, **kwargs)
        # print('generator', generator)
        while True:

            # Get augmentend image samples
            ori = next(generator1)

            mask = np.stack([
                get_mask(seed, Subject=subject)
                for _ in range(ori.shape[0])], axis=0
            )
            mask = np.concatenate([mask, mask], axis=-1)
            # Apply masks to all image sample
            masked = deepcopy(ori)
            masked = np.concatenate([masked, masked], axis=-1)
            masked[mask==0] = 1
            # masked[mask==0] = np.average(this)
            # Yield ([ori, masl],  ori) training batches
            # print(masked.shape, ori.shape)

            # gc.collect()
            # yield [masked, mask], lbt_t
            # mask = np.concatenate([mask, mask], axis=-1)
            # # Apply masks to all image sample
            # masked = deepcopy(ori)
            # masked = np.concatenate([masked, masked], axis=-1)
            # masked[mask==0] = 1
            # # masked[mask==0] = np.average(this)
            # # Yield ([ori, masl],  ori) training batches
            # # print(masked.shape, ori.shape)
            ori_t = np.concatenate([ori, ori], axis=-1)
            gc.collect()
            yield [masked, mask], ori_t


def get_set_input_images_gaussian_test(BATCH_SIZE, settings, img_rows, img_cols):


    # TRAIN_DIR = settings['training_folder']
    # VAL_DIR = settings['cross_validation_folder']
    TEST_DIR = settings['inference_folder']
    def print_info(filepath, data):
        filenames = [f for f in os.listdir(filepath + '/data')]
        input_files = [f for f in filenames if any(filetype in f.lower() for filetype in ['.jpeg', '.png', '.jpg'])]
        print(">> Found {} {} in {}".format(len(input_files), data, filepath))
        return len(input_files)

    # trd = print_info(TRAIN_DIR, 'training data')
    # vd = print_info(VAL_DIR, 'validation data')
    td = print_info(TEST_DIR, 'testing data')

    # Create testing generator
    test_datagen = AugmentingDataGenerator_gaussian_test(rescale=1./256)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        subject='test',
        target_size=(img_rows, img_cols),
        batch_size=int(td))

    return test_generator


def preprocess_run(BATCH_SIZE, settings, img_rows, img_cols, sub):
    if sub == 'train_test':
        if settings['rsegm']:
            return get_set_input_images_gaussian_train(BATCH_SIZE, settings, img_rows, img_cols)
    elif sub == 'train':
        if settings['rsegm']:
            return get_set_input_images_gaussian_train(BATCH_SIZE, settings, img_rows, img_cols)
    elif sub == 'test':
        if settings['rsegm']:
            return get_set_input_images_gaussian_test(BATCH_SIZE, settings, img_rows, img_cols)

    else:
        print('not supported!')
        return





