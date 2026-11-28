
import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras import layers, models

# =====================================
# 1. تحديد مسار البيانات
# =====================================

DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

# =====================================
# 2. تحميل بيانات التدريب والاختبار
# =====================================

X_train = np.load(os.path.join(DATA_FOLDER, "X_train.npy"))
X_test = np.load(os.path.join(DATA_FOLDER, "X_test.npy"))

y_train = np.load(os.path.join(DATA_FOLDER, "y_train.npy"))
y_test = np.load(os.path.join(DATA_FOLDER, "y_test.npy"))

print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)

# =====================================
# 3. تجهيز الصور لـ MobileNetV2
# =====================================

X_train = preprocess_input(X_train.astype("float32"))
X_test = preprocess_input(X_test.astype("float32"))

# =====================================
# 4. تطبيع الأسعار
# =====================================

price_mean = y_train.mean()
price_std = y_train.std()

y_train_scaled = (y_train - price_mean) / price_std
y_test_scaled = (y_test - price_mean) / price_std

print("Data loaded and prepared successfully!")

# =====================================
# 5. تحميل MobileNetV2
# =====================================

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# تجميد الطبقات الأصلية
base_model.trainable = False

print("MobileNetV2 loaded successfully!")

# =====================================
# 6. بناء نموذج CNN للتنبؤ بالأسعار
# =====================================

model = models.Sequential([

    layers.Input(shape=(224, 224, 3)),

    base_model,

    layers.GlobalAveragePooling2D(),

    layers.Dense(128, activation="relu"),

    layers.Dropout(0.3),

    layers.Dense(1)
])

# =====================================
# 7. إعداد النموذج
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mean_squared_error",
    metrics=["mae"]
)

# عرض بنية النموذج
model.summary()

# =====================================
# 8. تدريب النموذج
# =====================================

history = model.fit(
    X_train,
    y_train_scaled,
    validation_split=0.2,
    epochs=20,
    batch_size=16,
    verbose=1
)

# =====================================
# 9. حفظ النموذج
# =====================================

model.save(
    os.path.join(DATA_FOLDER, "cnn_house_price_model.keras")
)

print("\nCNN model trained and saved successfully!")
