import pandas as pd
import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# =====================================
# 1. تحديد مسار البيانات
# =====================================

DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

# =====================================
# 2. تحميل بيانات الاختبار
# =====================================

X_test = np.load(os.path.join(DATA_FOLDER, "X_test.npy"))
y_test = np.load(os.path.join(DATA_FOLDER, "y_test.npy"))
test_ids = np.load(
    os.path.join(DATA_FOLDER, "test_ids.npy")
)
# =====================================
# 3. تحميل النموذج المدرب
# =====================================

model = tf.keras.models.load_model(
    os.path.join(DATA_FOLDER, "cnn_house_price_model.keras")
)

# =====================================
# 4. استرجاع معاملات تطبيع الأسعار
# =====================================

y_train = np.load(os.path.join(DATA_FOLDER, "y_train.npy"))

price_mean = y_train.mean()
price_std = y_train.std()

# =====================================
# 5. تجهيز الصور والتنبؤ
# =====================================

from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

X_test = preprocess_input(X_test.astype("float32"))

predictions_scaled = model.predict(X_test)

# إعادة الأسعار إلى قيمتها الأصلية
predictions = predictions_scaled.flatten() * price_std + price_mean

# =====================================
# 6. حساب مقاييس التقييم
# =====================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

# =====================================
# 7. عرض النتائج
# =====================================

print("\n===== CNN EVALUATION RESULTS =====")

print("MAE:", round(mae, 2), "USD")
print("RMSE:", round(rmse, 2), "USD")
print("R2 Score:", round(r2, 4))

print("\n===== FIRST 10 PREDICTIONS =====")

for i in range(10):
    print(
        f"House ID {test_ids[i]} | "
        f"Actual: {y_test[i]:.2f} USD | "
        f"Predicted: {predictions[i]:.2f} USD"
    )
# =====================================
# 8. حفظ توقعات CNN
# =====================================

results = pd.DataFrame({
    "house_id": test_ids,
    "actual_price": y_test,
    "cnn_predicted_price": predictions
})

output_path = os.path.join(
    DATA_FOLDER, "cnn_predictions.csv"
)

results.to_csv(output_path, index=False)

print("\nCNN predictions saved successfully!")
print("File:", output_path)