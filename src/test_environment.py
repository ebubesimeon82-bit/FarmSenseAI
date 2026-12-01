import tensorflow as tf
import numpy as np
import cv2


print ("TensorFlow",tf.__version__)
print("Numpy",np.__version__)
print("Opencv",cv2.__version__)

print("Avaliable device:")
print(tf.config.list_physical_devices())