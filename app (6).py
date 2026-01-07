

# =========================
# 🌿 PLANT DISEASE PREDICTION (INTERACTIVE COLAB – GREEN THEME)
# =========================




import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import os

# =========================
# 🎨 GREEN THEME SETTINGS
# =========================
plt.style.use("seaborn-v0_8-whitegrid")
GREEN = "#2ecc71"
DARK_GREEN = "#145a32"

# =========================
# ⚙️ PARAMETERS
# =========================
IMAGE_SIZE = 256
BATCH_SIZE = 32
EPOCHS = 5
DATASET_PATH = "/content/drive/MyDrive/PlantVillage"

# =========================
# 📂 LOAD DATASET (TRAIN / VAL)
# =========================
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print("🌱 Classes:", class_names)

# =========================
# ⚡ DATA OPTIMIZATION
# =========================
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# =========================
# 🧠 BUILD CNN MODEL
# =========================
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1)
])

model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)),
    data_augmentation,
    layers.Conv2D(32, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D(2,2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(len(class_names), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# =========================
# 🚀 TRAIN MODEL
# =========================
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

model.save("plant_disease_cnn.h5")
print("✅ Model saved as plant_disease_cnn.h5")

# =========================
# 📈 TRAINING HISTORY (GREEN THEME)
# =========================
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
loss = history.history['loss']
val_loss = history.history['val_loss']

epochs_range = range(EPOCHS)

plt.figure(figsize=(14,5))
plt.suptitle("🌿 Model Training Performance", fontsize=16, color=DARK_GREEN)

plt.subplot(1,2,1)
plt.plot(epochs_range, acc, label="Training Accuracy", color=GREEN, marker='o')
plt.plot(epochs_range, val_acc, label="Validation Accuracy", color=DARK_GREEN, marker='o')
plt.title("Accuracy", color=DARK_GREEN)
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()

plt.subplot(1,2,2)
plt.plot(epochs_range, loss, label="Training Loss", color=GREEN, marker='o')
plt.plot(epochs_range, val_loss, label="Validation Loss", color=DARK_GREEN, marker='o')
plt.title("Loss", color=DARK_GREEN)
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()

plt.tight_layout()
plt.show()

# =========================
# 🔍 PREDICT NEW IMAGE (GREEN STYLE)
# =========================
from google.colab import files
uploaded = files.upload()

for fn in uploaded.keys():
    img = Image.open(fn).resize((IMAGE_SIZE, IMAGE_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100

    plt.figure(figsize=(5,5))
    plt.imshow(img)
    plt.title(
        f"🌱 Disease: {predicted_class}\nConfidence: {confidence:.2f}%",
        color=DARK_GREEN,
        fontsize=12
    )
    plt.axis('off')
    plt.show()
