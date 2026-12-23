from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import argparse
import glob
import cv2
import numpy as np
import pickle
import random
import collections
import time
from tensorflow.python.client import device_lib
import sys

file_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, file_dir)
from dataset import *
from model import *
sys.path.remove(file_dir)

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--gan_weight", default=1.0, type=float)
parser.add_argument("--l1_weight", default=10.0, type=float)
parser.add_argument("--lr_G", type=float, default=1e-3)
parser.add_argument("--lr_D", type=float, default=1e-4)
parser.add_argument("--beta1", type=float, default=0.5)
parser.add_argument("--initialized", type=int, default=1, help="")

a = parser.parse_args()

filename = os.path.basename(os.path.normpath(a.input_dir))
print("Output Filename: %s"%(filename))
initial_file = a.input_dir + '/texture.png'
dataset = create_dataset(a.input_dir, initial_file, Cache=False)

if not os.path.exists(a.output_dir):
    os.makedirs(a.output_dir)

if a.initialized == 1:
    model = create_model(dataset,a.lr_D,a.lr_G,a.beta1,initial_file)
else:
    model = create_model(dataset,a.lr_D,a.lr_G,a.beta1,None)

logdir = a.output_dir
max_steps = 4001

# 預設 TF 會一次佔滿 GPU 記憶體；在 Windows 上這也會算進系統 commit 額度，
# 導致 OpenCV 等其他配置失敗。改成用多少配多少。
config = tf.ConfigProto()
config.gpu_options.allow_growth = True
sess = tf.Session(config=config)
sess.run(tf.global_variables_initializer())

for step in range(max_steps):
    fetches = {
        "train": model.train,
        "global_step": model.global_step,
        'lossG': model.gen_loss_GAN,
        'lossL1': model.gen_loss_L1,
        'lossD': model.discrim_loss,
    }
    if step % 100 == 0:
        fetches['outputs'] = model.texture

    results = sess.run(fetches)

    if step % 100 == 0:
        imwrite('%s/%06d.png'%(a.output_dir,step//100),\
            (np.clip(results['outputs'][0] * 0.5 + 0.5,0,1)\
                * 255).astype('uint8'))

    if step % 10 == 0:
        print('iter=%d, lossL1=%.4f lossG=%.4f lossD=%.4f'%\
            (results["global_step"], results['lossL1'],\
            results['lossG'], results['lossD']))

    if step == max_steps - 1:
        imwrite('%s/%s.png'%(a.output_dir,filename),\
            (np.clip(results['outputs'][0] * 0.5 + 0.5,0,1)\
                * 255).astype('uint8'))
