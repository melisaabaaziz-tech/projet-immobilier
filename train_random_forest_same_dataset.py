
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =====================================
# 1. تحديد المسارات
# =====================================

DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset"
)

PROCESSED_FOLDER = os.path.join(
    DATA_FOLDER, "processed"
)

# =====================================
# 2. تحميل Dataset المشترك
# =====================================

df = pd.read_csv(
    os.path.join(DATA_FOLDER, "houses.csv")
)

print("Dataset loaded:", df.shape)

# =====================================
# 3. تحميل نفس تقسيم CNN
# =====================================

train_ids = np.load(
    os.path.join(PROCESSED_FOLDER, "train_ids.npy")
)

test_ids = np.load(
    os.path.join(PROCESSED_FOLDER, "test_ids.npy")
)

df = df.set_index("house_id")

train_df = df.loc[train_ids]
test_df = df.loc[test_ids]

# =====================================
# 4. تحديد الخصائص والهدف
# =====================================

features = [
    "bedrooms",
    "bathrooms",
    "area",
    "zipcode"
]

X_train = train_df[features].copy()
X_test = test_df[features].copy()

y_train = train_df["price"]
y_test = test_df["price"]

# Zipcode يمثل الموقع، لذلك نتعامل معه كفئة
X_train["zipcode"] = X_train["zipcode"].astype(str)
X_test["zipcode"] = X_test["zipcode"].astype(str)

numeric_cols = [
    "bedrooms",
    "bathrooms",
    "area"
]

categorical_cols = ["zipcode"]

# =====================================
# 5. تجهيز البيانات
# =====================================

numeric_pipeline = make_pipeline(
    SimpleImputer(strategy="median")
)

categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_cols),
    ("cat", categorical_pipeline, categorical_cols)
])

# =====================================
# 6. بناء Random Forest
# =====================================

model = make_pipeline(
    preprocessor,
    RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
)

# =====================================
# 7. تدريب النموذج
# =====================================

model.fit(X_train, y_train)

print("\nRandom Forest training completed!")

# =====================================
# 8. التنبؤ على نفس اختبار CNN
# =====================================

predictions = model.predict(X_test)

# =====================================
# 9. تقييم النموذج
# =====================================

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n===== RANDOM FOREST RESULTS =====")

print("MAE:", round(mae, 2), "USD")
print("RMSE:", round(rmse, 2), "USD")
print("R2 Score:", round(r2, 4))

# =====================================
# 10. حفظ التوقعات
# =====================================

results = pd.DataFrame({
    "house_id": test_ids,
    "actual_price": y_test.values,
    "rf_predicted_price": predictions
})

results.to_csv(
    os.path.join(
        PROCESSED_FOLDER,
        "rf_predictions.csv"
    ),
    index=False
)

# حفظ النموذج
joblib.dump(
    model,
    os.path.join(
        PROCESSED_FOLDER,
        "random_forest_model.joblib"
    )
)

print("\nRandom Forest model saved successfully!")
print("Predictions saved in rf_predictions.csv")
