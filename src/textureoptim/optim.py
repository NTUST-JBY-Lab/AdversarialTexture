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

def main():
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
    optimize_texture(a.input_dir, a.output_dir, a.gan_weight, a.l1_weight, a.lr_G, a.lr_D, a.beta1, a.initialized)

def optimize_texture(input_dir, output_dir, gan_weight=1.0, l1_weight=10.0, lr_G=1e-3, lr_D=1e-4, beta1=0.5, initialized=1):
    filename = os.path.basename(os.path.normpath(input_dir))
    print("Output Filename: %s"%(filename))
    initial_file = input_dir + '/texture.png'

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    max_steps = 4001

    # 預設 TF 會一次佔滿 GPU 記憶體；在 Windows 上這也會算進系統 commit 額度，
    # 導致 OpenCV 等其他配置失敗。改成用多少配多少。
    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True

    # 每次呼叫都建一張新的 graph，結束時關閉 session：
    # 同一個 process 內可以重複呼叫（例如連續處理多個場景），
    # 不會出現變數重複建立的錯誤，GPU 記憶體也會在結束時釋放。
    with tf.Graph().as_default():
        dataset = create_dataset(input_dir, initial_file, Cache=False)

        if initialized == 1:
            model = create_model(dataset,lr_D,lr_G,beta1,initial_file)
        else:
            model = create_model(dataset,lr_D,lr_G,beta1,None)

        with tf.Session(config=config) as sess:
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
                    imwrite('%s/%06d.png'%(output_dir,step//100),\
                        (np.clip(results['outputs'][0] * 0.5 + 0.5,0,1)\
                            * 255).astype('uint8'))

                if step % 10 == 0:
                    print('iter=%d, lossL1=%.4f lossG=%.4f lossD=%.4f'%\
                        (results["global_step"], results['lossL1'],\
                        results['lossG'], results['lossD']))

                if step == max_steps - 1:
                    imwrite('%s/%s.png'%(output_dir,filename),\
                        (np.clip(results['outputs'][0] * 0.5 + 0.5,0,1)\
                            * 255).astype('uint8'))

if __name__ == "__main__":
    main()
