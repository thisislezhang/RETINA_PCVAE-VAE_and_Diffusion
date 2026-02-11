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

def TrainandTest_settings_imagesize(traintest_config):
    image_size = traintest_config.getint('diffusion',
                                                     'image_size')
    return image_size

def TrainandTest_settings(traintest_config):

    settings = {}

    settings['training_folder'] = traintest_config.get('diffusion', 'training_folder')
    settings['training_label1'] = traintest_config.get('diffusion', 'training_label1')
    settings['training_label2'] = traintest_config.get('diffusion', 'training_target_image')
    # settings['onthefly-gt_test'] = traintest_config.get('diffusion', 'onthefly-gt_test')
    # settings['onthefly-bin_test'] = traintest_config.get('diffusion', 'onthefly-bin_test')
    # settings['onthefly-rnd_test'] = traintest_config.get('diffusion', 'onthefly-rnd_test')

    # onthefly - gt_test = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / onthefly - gt_test
    # onthefly - bin_test = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / onthefly - bin_test
    # onthefly - rnd_test = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / onthefly - rnd_test
    # settings['inference_folder_gt'] = traintest_config.get('diffusion', 'inference_folder_gt')
    settings['inference_folder_bin'] = traintest_config.get('diffusion', 'inference_folder_bin')
    settings['inference_folder_rnd'] = traintest_config.get('diffusion', 'inference_folder_target_image')
    # inference_folder_gt = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / IMG_gt_test
    # inference_folder_bin = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / IMG_bin_test
    # inference_folder_rnd = / home / kevinb / Videos / RETINA_PCVAE - and_Diffusion_OXFORDX / TRAN_VALID / RAND_IMG_test
    settings['debug'] = traintest_config.get('diffusion', 'debug')
    settings['save_tmp'] = (traintest_config.get('diffusion', 'save_tmp'))
    # settings['rsegm'] = (traintest_config.get('nets', 'rsegm'))
    settings['gpu_set'] = traintest_config.get('diffusion', 'multi_gpu_set')
    # settings['learnedmodel'] = traintest_config.get('diffusion', 'learnedmodel')
    settings['model_saved_paths'] = None
    settings['max_epochs'] = traintest_config.getint('diffusion', 'max_epochs')
    settings['patience'] = traintest_config.getint('diffusion', 'patience')
    settings['net_verbose'] = traintest_config.getint('diffusion', 'net_verbose')
    settings['tensorboard'] = traintest_config.get('tensorboard', 'tensorboard_folder')
    settings['port'] = traintest_config.getint('tensorboard', 'port')
    settings['load_weights'] = True
    settings['randomize_train'] = True
    settings['error_tolerance'] = traintest_config.getfloat('diffusion',
                                                   'error_tolerance')

    # settings['learnedmodel_model'] = traintest_config.get('diffusion',
    #                                                  'learnedmodel_model')
    settings['num_layers'] = None

    # [diffusion]
    # dataset_repetitions = 2500
    settings['dataset_repetitions'] = traintest_config.getint('diffusion',
                                                   'dataset_repetitions')
    # num_epochs = 550
    settings['num_epochs'] = traintest_config.getint('diffusion',
                                                   'num_epochs')
    # image_size = 64
    settings['image_size'] = traintest_config.getint('diffusion',
                                                   'image_size')
    # kid_image_size = 75
    settings['kid_image_size'] = traintest_config.getint('diffusion',
                                                   'kid_image_size')
    # kid_diffusion_steps = 5
    settings['kid_diffusion_steps'] = traintest_config.getint('diffusion',
                                                         'kid_diffusion_steps')

    # plot_diffusion_steps = 20
    settings['plot_diffusion_steps'] = traintest_config.getint('diffusion',
                                                         'plot_diffusion_steps')
    # min_signal_rate = 0.02
    settings['min_signal_rate'] = traintest_config.getfloat('diffusion',
                                                   'min_signal_rate')
    # max_signal_rate = 0.95
    settings['max_signal_rate'] = traintest_config.getfloat('diffusion',
                                                   'max_signal_rate')
    # embedding_dims = 32
    settings['embedding_dims'] = traintest_config.getint('diffusion',
                                                         'embedding_dims')
    # embedding_max_frequency = 1000.0
    settings['embedding_max_frequency'] = traintest_config.getfloat('diffusion',
                                                   'embedding_max_frequency')
    # block_depth = 2
    settings['block_depth'] = traintest_config.getint('diffusion',
                                                         'block_depth')
    # batch_size = 64
    settings['batch_size'] = traintest_config.getint('diffusion',
                                                         'batch_size')
    # ema = 0.999
    settings['ema'] = traintest_config.getfloat('diffusion',
                                                   'ema')
    # learning_rate = 1e-3
    settings['learning_rate'] = traintest_config.getfloat('diffusion',
                                                   'learning_rate')
    # weight_decay = 1e-4

    settings['weight_decay'] = traintest_config.getfloat('diffusion',
                                                   'weight_decay')


    keys = list(settings.keys())
    for k in keys:
        value = settings[k]
        if value == 'True':
            settings[k] = True
        if value == 'False':
            settings[k] = False

    return settings

def Train_Test_settings_show(settings):
    print('\x1b[6;30;45m' + '                   ' + '\x1b[0m')
    print('\x1b[6;30;45m' + 'Train/Test settings' + '\x1b[0m')
    print('\x1b[6;30;45m' + '                   ' + '\x1b[0m')
    print(" ")
    keys = list(settings.keys())
    for key in keys:
        print(CRED + key, ':' + CEND, settings[key])
    print('\x1b[6;30;45m' + '                   ' + '\x1b[0m')