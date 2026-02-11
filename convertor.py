
import os
import math
import matplotlib.pyplot as plt
import tensorflow as tf
import tensorflow_datasets as tfds

from tensorflow import keras
from keras import layers


import cv2, os
import cv2
import numpy as np


base_path = "/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_Diffusion/diffusion_example/image/"
new_path = "/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_Diffusion/TRAN_VALID/IMAGES/data/"
for infile in os.listdir(base_path):
    print ("file : " + infile)
    read = cv2.imread(base_path + infile)
    outfile = infile.split('.')[0] + '.jpg'
    cv2.imwrite(new_path+outfile,read,[int(cv2.IMWRITE_JPEG_QUALITY), 200])



#
# im1 = cv2.imread('/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_update/DIf_train_test/Source_image/STAR 01_OSC.jpg')
# im2 = cv2.imread('/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_update/DIf_train_test/Source_image/STAR 02_ODC.jpg')
#
# im1 = np.array(im1)
# im2 = np.array(im2)
# print("im1", im1.shape)
# print("im2", im2.shape)
#
# im12 = np.concatenate((im1, im2), axis=-1)
#
# print("im12", np.array(im12).shape)
#
# x_isoul = im12[:,:,:3]
# x_isoul2 = im12[:,:,3:]
#
# cv2.imwrite('/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_update/DIf_train_test/xtest/test1.jpg',x_isoul,[int(cv2.IMWRITE_JPEG_QUALITY), 200])
#
# cv2.imwrite('/home/kevinb/Videos/RETINA_PCVAE-OXFORDX_update/DIf_train_test/xtest/test2.jpg',x_isoul2,[int(cv2.IMWRITE_JPEG_QUALITY), 200])