import tensorflow as tf

# number of cassava disease classes
num_classes = 5

# load Mobilev2
base_model = tf.keras.applications.MobileNetV2(
  input_shape = (224,224,3),
  include_top = False,
  weights = "imagenet"
)

# freeze pretrained layer
base_model.trainable = False

# build our classification model
input = tf.keras.Input(shape =(224,224,3))
x = base_model(input,training = False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.2)(x)
outputs = tf.keras.layers.Dense(num_classes,activation="softmax")(x)
model = tf.keras.Model(input,outputs)
# compile model
model.compile(
  optimizer=tf.keras.optimizers.Adam(learning_rate = 0.0001),
  loss = "sparse_categorical_crossentropy", metrics=["accuracy"]
)

# Display model architecture
model.summary()