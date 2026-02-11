# --------------------------------------------------
#
#     Copyright (C) {2020-2021} Kevin Bronik
#     UCL Computer Science
#     https://www.ucl.ac.uk/computer-science/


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
#     {Variational Auto Encoder (VAE) Gaussian Uniform Boltzmann}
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


THIS_PATH = os.path.split(os.path.realpath(__file__))[0]
Image_p1 = '/Users/kevinbronik/Desktop/RETINA_VAE-OXFORD/training_testing_examples/check/STAR 39_ODC_AV 2.tif'
Image_p2 = '/Users/kevinbronik/Desktop/RETINA_VAE-OXFORD/training_testing_examples/check/STAR 39_ODC_AV 3.tif'
# data_gen_args = dict(rescale=1./255)
# mask_gen_args = dict()
from matplotlib import cbook, colors as mcolors

def flatten_this(l):

    return flatten_this(l[0]) + (flatten_this(l[1:]) if len(l) > 1 else []) if type(l) is list else [l]

original_image1 = mpimg.imread(Image_p1)
original_image2 = mpimg.imread(Image_p2)
original_image1 = np.add(original_image1, 100)
# inverted = np.invert(original_image1)
original_image1 = np.abs(256-original_image1)
original_image2 = np.abs(256-original_image2)
print(original_image1)
print(original_image2)
fig, ax= plt.subplots()
# fig = plt.figure()
# original_image1 = ax.imshow(original_image1, aspect='auto', extent=(1,15,0.3,0.7), alpha=0.5, zorder=-1)

# plt.imshow(original_image1)
# with cbook.get_sample_data('grace_hopper.jpg') as image_file:
#     image = plt.imread(image_file)
# original_image1 = plt.imread(
#         cbook.get_sample_data(Image_p1))
# original_image2 = plt.imread(
#         cbook.get_sample_data(Image_p2))
# x = np.array(x).astype(float)
#
# print(np.max(x))
# print(np.min(x))
# print(x[np.nonzero(x < 255)])
#
#
# x[x>253] = 0
#
# _, axes = plt.subplots(1, 1)
# axes.imshow(x)
# print(original_image1[np.nonzero(original_image1)])
# print(original_image2[np.nonzero(original_image2)])
x = np.add(original_image1, original_image2)
# print(np.array(original_image1).shape)
# print(x[np.nonzero(x)])
# plt.plot(inverted)
# ax.set(facecolor="orange")
# gray = lambda rgb : np.dot(rgb[... , :3], [0.299 , 0.587, 0.114])
# gray = gray(original_image1)
ax = plt.imshow(original_image1, cmap=plt.get_cmap(name='gray'))
plt.savefig('/Users/kevinbronik/Desktop/RETINA_VAE-OXFORD/training_testing_examples/check/xyx.jpg', transparent=True)

# fig.patch.set_facecolor('xkcd:mint green')
# fig.savefig('/Users/kevinbronik/Desktop/RETINA_VAE-OXFORD/training_testing_examples/check/xyx.jpg')

plt.close()