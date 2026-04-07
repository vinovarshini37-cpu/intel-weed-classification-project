import tensorflow as tf
import matplotlib.pyplot as plt

# image settings
img_size = (224, 224)
batch_size = 16

# load training data
train_data = tf.keras.utils.image_dataset_from_directory(
    "train",
    image_size=img_size,
    batch_size=batch_size
)

# load validation data
val_data = tf.keras.utils.image_dataset_from_directory(
    "val",
    image_size=img_size,
    batch_size=batch_size
)

# use pretrained MobileNetV2
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

# build model
model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(3, activation="softmax")
])

# compile
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# train
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=20
)

# save model
model.save("weed_classifier_model.keras")
# plot graph
plt.plot(history.history["accuracy"])
plt.plot(history.history["val_accuracy"])
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training Accuracy")
plt.legend(["Train", "Validation"])
plt.show()


test_data = tf.keras.utils.image_dataset_from_directory(
    "test",
    image_size=img_size,
    batch_size=batch_size
)

test_loss, test_acc = model.evaluate(test_data)

print("Final Test Accuracy:", test_acc * 100)