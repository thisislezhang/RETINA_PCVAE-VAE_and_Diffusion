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
import platform
host_os = platform.system()
if host_os == 'Darwin':
    import click
else:
    pass
import shutil

import sys
import configparser
import numpy as np
import tensorflow as tf
from sources.VAE_preprocess_data import preprocess_run
from sources.VAE_get_settings import TrainandTest_settings, Train_Test_settings_show
import matplotlib.pyplot as plt
from copy import deepcopy
import xlsxwriter

prediction_image_outputs_PATH = os.path.split(os.path.realpath(__file__))[0]
sys.path.append(os.path.join(prediction_image_outputs_PATH, 'libs'))

import scipy.ndimage
def zoomArray(inArray, finalShape, sameSum=False,
              zoomFunction=scipy.ndimage.zoom, **zoomKwargs):
    inArray = np.asarray(inArray, dtype=np.double)
    inShape = inArray.shape
    assert len(inShape) == len(finalShape)
    mults = []  # multipliers for the final coarsegraining
    for i in range(len(inShape)):
        if finalShape[i] < inShape[i]:
            mults.append(int(np.ceil(inShape[i] / finalShape[i])))
        else:
            mults.append(1)
    # shape to which to blow up
    tempShape = tuple([i * j for i, j in zip(finalShape, mults)])

    # stupid zoom doesn't accept the final shape. Carefully crafting the
    # multipliers to make sure that it will work.
    zoomMultipliers = np.array(tempShape) / np.array(inShape) + 0.0000001
    assert zoomMultipliers.min() >= 1

    # applying scipy.ndimage.zoom
    rescaled = zoomFunction(inArray, zoomMultipliers, **zoomKwargs)

    for ind, mult in enumerate(mults):
        if mult != 1:
            sh = list(rescaled.shape)
            assert sh[ind] % mult == 0
            newshape = sh[:ind] + [sh[ind] // mult, mult] + sh[ind + 1:]
            rescaled.shape = newshape
            rescaled = np.mean(rescaled, axis=ind + 1)
    assert rescaled.shape == finalShape

    if sameSum:
        extraSize = np.prod(finalShape) / np.prod(inShape)
        rescaled /= extraSize
    return rescaled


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

# check and remove the folder which dose not contain the necessary modalities before prepossessing step

def check_inputs(current_folder, settings, choice):


    erf =os.path.join(prediction_image_outputs_PATH, 'InputIssueReportfile.txt')
    f = open(erf, "a")
    host_os = platform.system()
    if host_os == 'Darwin':
        if os.path.isdir(os.path.join(settings['training_folder'], current_folder)):
            if len(os.listdir(os.path.join(settings['training_folder'], current_folder))) == 0:
                print(('Directory:', current_folder, 'is empty'))
                print('Warning: if the  directory is not going to be removed, the Training could be later stopped!')
                if click.confirm('The empty directory will be removed. Do you want to continue?', default=True):
                    f.write("The empty directory: %s has been removed from Training set!" % current_folder + os.linesep)
                    f.close()
                    shutil.rmtree(os.path.join(settings['training_folder'], current_folder), ignore_errors=True)
                    return
                return
        else:
            pass

    else:
        pass

        #return True


def overall_config():

    traintest_config = configparser.SafeConfigParser()
    traintest_config.read(os.path.join(prediction_image_outputs_PATH, 'config', 'configuration_VAE.cfg'))

    settings = TrainandTest_settings(traintest_config)
    settings['tmp_folder'] = prediction_image_outputs_PATH + '/tmp'
    settings['standard_lib'] = prediction_image_outputs_PATH + '/libs'
    # set paths taking into account the host OS
    host_os = platform.system()

    if settings['debug']:
        Train_Test_settings_show(settings)

    return settings

def lib_config(settings):

    device = str(settings['gpu_number'])
    print("DEBUG: ", device)
    os.environ['KERAS_BACKEND'] = 'tensorflow'
    os.environ["CUDA_VISIBLE_DEVICES"] = device


def train_network_vae(settings):


    from sources.VAE_main_def import train_vae_model
    from sources.VAE_model import build_and_compile_models

    lib_config(settings)

    all_folders = os.listdir(settings['training_folder'])
    all_folders.sort()
    # check and remove the folder which dose not contain the necessary modalities before prepossessing step
    for check in all_folders:
        check_inputs(check, settings, 'training')

    # update scan list after removing  the unnecessary folders before prepossessing step
    training_folders = os.listdir(settings['training_folder'])
    training_folders.sort()

    settings['train_test'] = 'training'
    settings['training_folder'] = os.path.normpath(settings['training_folder'])
    tmpx = settings['training_folder']
    all_foldersx = os.listdir(settings['cross_validation_folder'])
    all_foldersx.sort()
    # check and remove the folder which dose not contain the necessary modalities before prepossessing step
    settings['training_folder'] = settings['cross_validation_folder']
    for check in all_foldersx:
        check_inputs(check, settings, 'training')

    cross_valid_folders = os.listdir(settings['cross_validation_folder'])
    cross_valid_folders.sort()

    settings['cross_validation_folder'] = os.path.normpath(settings['cross_validation_folder'])
    settings['training_folder'] = os.path.normpath(tmpx)
    latent_dim = 2048
    if settings['rsegm']:
        BATCH_SIZE = 1
    else:
        BATCH_SIZE = 32
    img_rows = 400
    img_cols = 400
    # train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID = preprocess_run(BATCH_SIZE, settings, img_rows, img_cols)
    #
    train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID = \
        preprocess_run(BATCH_SIZE, settings, img_rows, img_cols, 'train')
    print("> CNN: Starting training session")

    settings['model_saved_paths'] = os.path.join(prediction_image_outputs_PATH, 'models')
    settings['load_weights'] = False


    # --------------------------------------------------
    # initialize the CNN and train the classifier
    # --------------------------------------------------
    # test_generator = None
    model = build_and_compile_models(settings, img_rows, img_cols, latent_dim)
    print('\x1b[6;30;44m' + 'Currently running TensorFlow version:' + '\x1b[0m', tf.__version__ )

    model = train_vae_model(model, train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID,
                            settings, prediction_image_outputs_PATH)
    print('\x1b[6;30;44m' + '...........................................' + '\x1b[0m')
    print('\x1b[6;30;44m' + 'Training of network done successfully' + '\x1b[0m')
    print('\x1b[6;30;44m' + '...........................................' + '\x1b[0m')
    print('')


def check_oututs(current_folder, settings, choice='testing'):

    erf =os.path.join(prediction_image_outputs_PATH, 'OutputIssueReportfile.txt')
    f = open(erf, "a")
    host_os = platform.system()
    if host_os == 'Darwin':
        if os.path.isdir(os.path.join(settings['inference_folder'], current_folder)):
            if len(os.listdir(os.path.join(settings['inference_folder'], current_folder))) == 0:
                print(('Directory:', current_folder, 'is empty'))
                print('Warning: if the  directory is not going to be removed, the Testing could be later stopped!')
                if click.confirm('The empty directory will be removed. Do you want to continue?', default=True):
                    f.write("The empty directory: %s has been removed from Testing set!" % current_folder + os.linesep)
                    f.close()
                    shutil.rmtree(os.path.join(settings['inference_folder'], current_folder), ignore_errors=True)
                    return
                return
        else:
            pass
    else:
        pass




def prediction_models(model, test_generator, settings, Image_save):

    if settings['rsegm']:
            print('\x1b[6;30;41m' + "Inferring the model (RESEGM)-Gaussian" + '\x1b[0m')
            # test_data = next(test_generator)
            # (masked, mask), ori = test_data
            # # [masked, mask], lbl
            # pred_img1, pred_img2 = model['model'].predict([masked, mask])
            test_data = next(test_generator)
            (masked, mask), lbl_t = test_data
            # next_noisy_images1 = initial_noise[:, :, :, :3]
            # # next_noisy_images2 = initial_noise[:, :, :, 3:6]
            msk1 = masked[:, :, :, :3]
            msk2 = masked[:, :, :, 3:6]
            lbl1 = lbl_t[:, :, :, :3]
            lbl2 = lbl_t[:, :, :, 3:6]
            # [masked, mask], lbl
            prd_t = model['model'].predict([masked, mask])
            pred_img1 = prd_t[:, :, :, :3]
            pred_img2 = prd_t[:, :, :, 3:6]
            # Clear current output and display test_done images
            for i in range(len(lbl1)):
                _, axes = plt.subplots(2, 2, figsize=(40, 40))
                axes[0][0].imshow(msk1[i, :, :, :])

                axes[1][0].imshow(pred_img1[i, :, :, :])
                axes[0][0].set_title('Original Image', fontsize=65)
                axes[1][0].set_title('Predicted Segmentation Binary', fontsize=65)

                gray = lambda rgb: np.dot(rgb[..., :3], [0.299, 0.587, 0.114])
                gray = gray(msk1[i, :, :, :])
                axes[0][1].imshow(gray, cmap=plt.get_cmap(name='gray'))
                axes[1][1].imshow(pred_img2[i, :, :, :])
                axes[0][1].set_title('Original Image/gray', fontsize=65)
                axes[1][1].set_title('Predicted Segmentation Vein', fontsize=65)

                # axes[3][0].imshow(lbl3[i, :, :, :])
                # axes[3][1].imshow(pred_img3[i, :, :, :])
                # axes[3][0].set_title('Vein Label', fontsize=80)
                # axes[3][1].set_title('Predicted Segmentation', fontsize=80)

                plt.savefig(Image_save.format(i))
                plt.close()


# def image_out_epoch(model, epoch, test_generator, settings):
#
#     if settings['rsegm']:
#         print('\x1b[6;30;41m' + "Testing retina model-Gaussian, epoch[{}]".format(epoch + 1) + '\x1b[0m')
#         test_data = next(test_generator)
#         (masked, mask), lbl_t = test_data
#         # next_noisy_images1 = initial_noise[:, :, :, :3]
#         # # next_noisy_images2 = initial_noise[:, :, :, 3:6]
#         msk1 = masked[:, :, :, :3]
#         msk2 = masked[:, :, :, 3:6]
#         lbl1 = lbl_t[:, :, :, :3]
#         lbl2 = lbl_t[:, :, :, 3:6]
#         # [masked, mask], lbl
#         prd_t = model.predict([masked, mask])
#         pred_img1 = prd_t[:, :, :, :3]
#         pred_img2 = prd_t[:, :, :, 3:6]
#
#
#         # Clear current output and display test_done images
#         for i in range(len(lbl1)):
#             _, axes = plt.subplots(3, 2, figsize=(40, 80))
#             axes[0][0].imshow(msk1[i, :, :, :])
#             axes[1][0].imshow(lbl1[i, :, :, :])
#             axes[1][1].imshow(pred_img1[i, :, :, :])
#             axes[0][0].set_title('Original Image', fontsize=80)
#             axes[1][0].set_title('Binary Label', fontsize=80)
#             axes[1][1].set_title('Predicted Segmentation', fontsize=80)
#
#             gray = lambda rgb : np.dot(rgb[... , :3], [0.299 , 0.587, 0.114])
#             gray = gray(msk2[i, :, :, :])
#             axes[0][1].imshow(gray, cmap=plt.get_cmap(name='gray'))
#             axes[2][0].imshow(lbl2[i, :, :, :])
#             axes[2][1].imshow(pred_img2[i, :, :, :])
#             axes[0][1].set_title('Original Image/gray', fontsize=80)
#             axes[2][0].set_title('Vein Label', fontsize=80)
#             axes[2][1].set_title('Predicted Segmentation', fontsize=80)
#
#             # axes[3][0].imshow(lbl3[i, :, :, :])
#             # axes[3][1].imshow(pred_img3[i, :, :, :])
#             # axes[3][0].set_title('Vein Label', fontsize=80)
#             # axes[3][1].set_title('Predicted Segmentation', fontsize=80)
#
#
#             plt.savefig(Image_save.format(i, epoch + 1))
#             plt.close()


def infer_vae(settings):

    lib_config(settings)


    from sources.VAE_model import build_and_compile_models
    prediction_image_outputs_PATH = os.path.split(os.path.realpath(__file__))[0]

    settings['full_train'] = True
    settings['load_weights'] = True
    settings['model_saved_paths'] = os.path.join(prediction_image_outputs_PATH, 'models')
    settings['net_verbose'] = 0
    all_folders = os.listdir(settings['inference_folder'])
    all_folders.sort()
    # check and remove the folder which dose not contain the necessary modalities before prepossessing step
    for check in all_folders:
       check_oututs(check, settings)
    settings['train_test'] = 'testing'
    all_folders = os.listdir(settings['inference_folder'])
    all_folders.sort()
    latent_dim = 2048
    if  settings['rsegm']:
        BATCH_SIZE = 1
    else:
        BATCH_SIZE = 32
    img_rows = 400
    img_cols = 400
    model = build_and_compile_models(settings, img_rows, img_cols, latent_dim)
    test_generator = preprocess_run(BATCH_SIZE, settings, img_rows, img_cols, 'test')

    Image_save = prediction_image_outputs_PATH + '/prediction_image_outputs_VAE/img_{}.png'


    prediction_models(model, test_generator, settings, Image_save)
    print('\x1b[6;30;41m' + 'Result can be found in:     ' + '\x1b[0m')
    print(prediction_image_outputs_PATH + '/prediction_image_outputs_VAE')

    print('\x1b[6;30;41m' + 'Inference has been proceeded' + '\x1b[0m')

settings = overall_config()

print('\x1b[6;30;41m' + "                                       " + '\x1b[0m')
print('\x1b[6;30;41m' + "Starting  VAE  training ...            " + '\x1b[0m')
print('\x1b[6;30;41m' + "                                       " + '\x1b[0m')
infer_vae(settings)