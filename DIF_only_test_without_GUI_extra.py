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
from sources.DIF_preprocess_data_extra import preprocess_run_ext, preprocess_run_gpu_ext
from sources.DIF_get_settings_extra import TrainandTest_settings, Train_Test_settings_show
import matplotlib.pyplot as plt
from copy import deepcopy
# import xlsxwriter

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

    traintest_config = configparser.ConfigParser()
    traintest_config.read(os.path.join(prediction_image_outputs_PATH, 'config', 'configuration_diffusion_extra.cfg'))

    settings = TrainandTest_settings(traintest_config)
    # set paths taking into account the host OS
    host_os = platform.system()

    if settings['debug']:
        Train_Test_settings_show(settings)

    return settings
#
# def lib_config(settings):
#
#     device = str(settings['gpu_number'])
#     print("DEBUG: ", device)
#     os.environ['KERAS_BACKEND'] = 'tensorflow'
#     os.environ["CUDA_VISIBLE_DEVICES"] = device


def test_network_dif(settings):


    from sources.DIF_main_def_extra import test_dif_model_extra
    from sources.DIF_model_extra_test import build_and_compile_models

    # lib_config(settings)
    # strategy = tf.distribute.MirroredStrategy(devices=["GPU:0"])

    strategy = tf.distribute.MirroredStrategy()

    # os.environ['TF_CONFIG'] = json.dumps({
    #     'cluster': {
    #         'worker': ["localhost:12345", "localhost:23456"],
    #         'ps': ["localhost:34567"]
    #     },
    #     'task': {'type': 'worker', 'index': 0}
    # })

    # This implicitly uses TF_CONFIG for the cluster and current task info.
    # strategy = tf.distribute.experimental.MultiWorkerMirroredStrategy()

    # ...
    #
    # if strategy.cluster_resolver.task_type == 'worker':
    #
    # elif strategy.cluster_resolver.task_type == 'ps':

    # train_generator, val_generator, test_generator, STEP_SIZE_TRAIN, STEP_SIZE_VALID = preprocess_run(BATCH_SIZE, settings, img_rows, img_cols)
    #
    #
    if settings['gpu_set'] is True:
         xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID = preprocess_run_ext(settings)
         # xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID = preprocess_run_gpu(settings,
         #                                                                                                    strategy=strategy)
         print('Number of devices: {}'.format(strategy.num_replicas_in_sync))
    else:
         xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID = preprocess_run_ext(settings)

    print("Starting training session")

    settings['model_saved_paths'] = os.path.join(prediction_image_outputs_PATH, 'models')
    settings['load_weights'] = False


    # --------------------------------------------------
    # initialize the CNN and train the classifier
    # --------------------------------------------------
    # test_generator = None
    model = build_and_compile_models(settings, strategy=strategy)
    print('\x1b[6;30;44m' + 'Currently running TensorFlow version:' + '\x1b[0m', tf.__version__)


    test_dif_model_extra(model, xtran1, xval1, xtran2, xval2, xtran3, xval3, STEP_SIZE_TRAIN, STEP_SIZE_VALID,
                            settings, prediction_image_outputs_PATH)

    print('\x1b[6;30;41m' + 'Result can be found in:     ' + '\x1b[0m')
    print(prediction_image_outputs_PATH + '/prediction_image_diffusion_outputs_extra')

    print('\x1b[6;30;44m' + '....................................' + '\x1b[0m')
    print('\x1b[6;30;44m' + 'Testing of network done successfully' + '\x1b[0m')
    print('\x1b[6;30;44m' + 'Results can be found in the folder: ' + '\x1b[0m')
    print('\x1b[6;30;44m' + 'prediction_image_diffusion_outputs  ' + '\x1b[0m')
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



settings = overall_config()

print('\x1b[6;30;41m' + "                                                  " + '\x1b[0m')
print('\x1b[6;30;41m' + "Starting testing of Diffusion Model...            " + '\x1b[0m')
print('\x1b[6;30;41m' + "                                                  " + '\x1b[0m')
test_network_dif(settings)
