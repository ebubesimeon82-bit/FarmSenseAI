import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow.keras.applications import MobileNetV2
# image size setting
img_size = (224,224)
batch_size = 16

print("Loading cavassa dataset")

# loading without downloading it again
datasets, info = tfds.load("cassava",split={"train":"train",
                                            "validation":"validation",
                                            "test":"test"},
                                            as_supervised=True,
                                            with_info=True,
                                            data_dir="dataset/tfds",
                                            download= False)

# Display class name
class_name = info.features["label"].names

print("\nCassava disease classes:")
for index, name in enumerate(class_name):
  print(f"{index}: {name}")


# preprocessing function
def preprocess_image(image,label):
  # convert image to float
  image = tf.cast(image,tf.float32)

  # resize the image 
  image = tf.image.resize(image,img_size)

  # mobilenetv2 preprocessing
  tf.keras.applications.mobilenet_v2.preprocess_input(image)
  return image, label

# prepare training dataset
train_data  = (datasets["train"].shuffle(1000).map(preprocess_image,num_parallel_calls = tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE))
validation_data = (datasets["validation"].map(preprocess_image,num_parallel_calls = tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE))

# prepare test data
test_data = (datasets["test"].map(preprocess_image, num_parallel_calls = tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE))
# cheekinng the prepared dataset
images, label = next(iter(train_data))

print("\n Preprocessing Completed")
print("image batch size", images.shape)
print("label  batch shape:", label.shape)
print("Number of classes:",len(class_name))