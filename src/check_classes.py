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




def check_label_distribution(dataset, name):
    counts = np.zeros(5, dtype=int)

    for images, labels in dataset:
        counts += np.bincount(
            labels.numpy().astype(int).ravel(),
            minlength=5
        )

    print(f"\n{name} label distribution:")
    for i, count in enumerate(counts):
        print(f"Class {i}: {count} images")


check_label_distribution(train_data, "TRAINING DATA")
check_label_distribution(test_data, "TEST DATA")