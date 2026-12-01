import tensorflow_datasets as tfds
import matplotlib.pyplot as plt

train_data, info =tfds.load("cassava",split= "train", as_supervised=True,with_info=True,data_dir = "dataset/tfds",download=False)
class_name = info.features["label"].names

print("Cassava classes:")
for index, name in enumerate(class_name):
  print(f"{index}:{name}")
for image, label in train_data.take(1):
  label_id = int(label.numpy())
  

plt.figure(figsize=(6,6))
plt.imshow(image.numpy())
plt.title(class_name[label.numpy()])
plt.axis("off")
plt.show()