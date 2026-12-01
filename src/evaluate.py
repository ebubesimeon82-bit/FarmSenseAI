import tensorflow as tf
from preprocess_dataset import test_data

# load the trained model
model = tf.keras.models.load_model("best_farmsense_model.keras")

# evaluate the model
print("Evaluating the FarmSense AI model....")

test_loss, test_accuracy = model.evaluate(test_data)

# display resuilt
print("\nEvaluation Resuilt")
print("----------------------")
print(f"test_loss{test_loss:.4f}")
print(f"test_accuracy: {test_accuracy:.4f}")
print(f"Test accuracy: {test_accuracy*100:.2f}%")