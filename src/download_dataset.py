import tensorflow_datasets as tfds
print("Starting Cassava Dataset download")
(train_data, Validation_data,test_data), info= tfds.load("cassava",split=["train", "validation","test"], as_supervised=True,with_info=True,data_dir="./dataset/tfds")
print("\n Download completed")

# display dataset information
print("n/Class name:")
class_name = info.features["label"].names
for index, name in enumerate(class_name):
  print(f"{index}: {name}")

print("/n Dataset size")
print("Training", info.splits["train"].num_examples)
print("Validation:", info.splits["validation"].num_examples)
print("Test:", info.splits["test"].num_examples)

# inspect one training image
for image, label in train_data.take(1):
  print("\n Sample Image Label:",image.shape)
  print("Sample image label:",label.numpy())
  print("Sample image class:",class_name[label.numpy()])


