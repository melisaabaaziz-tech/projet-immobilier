
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    RandomFlip,
    RandomRotation,
    RandomZoom
)
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# 1. Paths:
DATA_FOLDER = os.path.join("data", "row", "houses_dataset")
PROCESSED = os.path.join(DATA_FOLDER, "processed")

# 2. Load data:
X_train = np.load(os.path.join(PROCESSED, "X_train.npy"))
X_test = np.load(os.path.join(PROCESSED, "X_test.npy"))

y_train = np.load(os.path.join(PROCESSED, "y_train.npy"))
y_test = np.load(os.path.join(PROCESSED, "y_test.npy"))

print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)

# 3. Normalize target prices
price_mean = y_train.mean()
price_std = y_train.std()

y_train_scaled = (y_train - price_mean) / price_std

# 4. Data augmentation
augmentation = tf.keras.Sequential([
    RandomFlip("horizontal"),
    RandomRotation(0.05),
    RandomZoom(0.10)
])

# 5. Load pretrained MobileNetV2
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

# 6. Build improved CNN
inputs = Input(shape=(224, 224, 3))

x = augmentation(inputs)
x = preprocess_input(x)

x = base_model(x, training=False)

x = GlobalAveragePooling2D()(x)

x = Dense(
    64,
    activation="relu",
    kernel_regularizer=l2(0.001)
)(x)

x = Dropout(0.5)(x)

outputs = Dense(1)(x)

model = Model(inputs, outputs)

# 7. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss="mse",
    metrics=["mae"]
)

# 8. Callbacks
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=8,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=3,
    min_lr=0.000001
)

# 9. Train
history = model.fit(
    X_train,
    y_train_scaled,
    validation_split=0.2,
    epochs=50,
    batch_size=16,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# 10. Save model and normalization values
model.save(
    os.path.join(PROCESSED, "cnn_improved_model.keras")
)

np.save(
    os.path.join(PROCESSED, "cnn_improved_price_mean.npy"),
    price_mean
)

np.save(
    os.path.join(PROCESSED, "cnn_improved_price_std.npy"),
    price_std
)

print("\nImproved CNN training completed!")
print("Model saved: cnn_improved_model.keras")
print("Best validation loss:", min(history.history["val_loss"]))
