import tensorflow as tf

from preprocess_dataset import train_data, validation_data
from model import model

# Training configuration
epochs = 5

# Callbacks
callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "best_farmsense_model.keras",
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2
    )
]

# Train the model
history = model.fit(
    train_data,
    validation_data=validation_data,
    epochs=epochs,
    callbacks=callbacks
)

# Save the trained model
model.save("farmsense_cassava_model.keras")

print("FarmSense AI training completed!")