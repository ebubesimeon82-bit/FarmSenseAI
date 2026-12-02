import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import sklearn
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from preprocess_dataset import test_data

# Cassava disease classes
class_names = ["cbb", "cbsd", "cgm", "cmd", "healthy"]

# Load trained model
model = tf.keras.models.load_model(
    "best_farmsense_model.keras"
)

# Collect actual labels and predictions
y_true = []
y_pred = []

print("Generating predictions...")

for images, labels in test_data:
    predictions = model.predict(images, verbose=0)

    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(predictions, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# Classification report
print("\nCLASSIFICATION REPORT")
print("----------------------")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("FarmSense AI - Confusion Matrix")
plt.tight_layout()
plt.show()


