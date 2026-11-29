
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


DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset"
)

PROCESSED_FOLDER = os.path.join(
    DATA_FOLDER, "processed"
)

# =====================================
# 2. تحميل Dataset المشترك
# ====================================

df = pd.read_csv(
    os.path.join(DATA_FOLDER, "houses.csv")
)

print("Dataset loaded:", df.shape)


train_ids = np.load(
    os.path.join(PROCESSED_FOLDER, "train_ids.npy")
)

test_ids = np.load(
    os.path.join(PROCESSED_FOLDER, "test_ids.npy")
)

df = df.set_index("house_id")

train_df = df.loc[train_ids]
test_df = df.loc[test_ids]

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

model = make_pipeline(
    preprocessor,
    RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
)

model.fit(X_train, y_train)

print("\nRandom Forest training completed!")



predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n===== RANDOM FOREST RESULTS =====")

print("MAE:", round(mae, 2), "USD")
print("RMSE:", round(rmse, 2), "USD")
print("R2 Score:", round(r2, 4))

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
joblib.dump(
    model,
    os.path.join(
        PROCESSED_FOLDER,
        "random_forest_model.joblib"
    )
)

print("\nRandom Forest model saved successfully!")
print("Predictions saved in rf_predictions.csv")
