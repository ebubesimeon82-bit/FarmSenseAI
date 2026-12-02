import numpy as np
from preprocess_dataset import train_data, test_data

print("TRAINING DATA")

images, labels = next(iter(train_data))

print("Image shape:", images.shape)
print("Labels:", labels.numpy())
print("Unique labels:", np.unique(labels.numpy()))

print("\nTEST DATA")

images, labels = next(iter(test_data))

print("Image shape:", images.shape)
print("Labels:", labels.numpy())
print("Unique labels:", np.unique(labels.numpy()))