
import os
import joblib
import numpy as np
import pandas as pd

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor

# 1. Paths
DATA_FOLDER = os.path.join("data", "row", "houses_dataset")
PROCESSED = os.path.join(DATA_FOLDER, "processed")

# 2. Load CNN data
X_train = np.load(os.path.join(PROCESSED, "X_train.npy"))
X_test = np.load(os.path.join(PROCESSED, "X_test.npy"))

y_train = np.load(os.path.join(PROCESSED, "y_train.npy"))
y_test = np.load(os.path.join(PROCESSED, "y_test.npy"))

train_ids = np.load(os.path.join(PROCESSED, "train_ids.npy"))
test_ids = np.load(os.path.join(PROCESSED, "test_ids.npy"))

# 3. Split training data
split_index = int(len(X_train) * 0.8)

X_base = X_train[:split_index]
X_meta = X_train[split_index:]

y_base = y_train[:split_index]
y_meta = y_train[split_index:]

base_ids = train_ids[:split_index]
meta_ids = train_ids[split_index:]

print("Base training houses:", len(base_ids))
print("Fusion training houses:", len(meta_ids))
print("Test houses:", len(test_ids))

# 4. Train CNN on base training houses only
print("\nTraining CNN for fusion...")

price_mean = y_base.mean()
price_std = y_base.std()

y_base_scaled = (y_base - price_mean) / price_std

base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
x = Dense(128, activation="relu")(x)
x = Dropout(0.3)(x)
output = Dense(1)(x)

cnn_model = Model(inputs=base_model.input, outputs=output)

cnn_model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

cnn_model.fit(
    preprocess_input(X_base.copy()),
    y_base_scaled,
    epochs=20,
    batch_size=16,
    verbose=1
)

# CNN predictions
cnn_meta_scaled = cnn_model.predict(
    preprocess_input(X_meta.copy()), verbose=0
).flatten()

cnn_test_scaled = cnn_model.predict(
    preprocess_input(X_test.copy()), verbose=0
).flatten()

cnn_meta = cnn_meta_scaled * price_std + price_mean
cnn_test = cnn_test_scaled * price_std + price_mean

# 5. Train Random Forest on the SAME base houses
print("\nTraining Random Forest for fusion...")

df = pd.read_csv(os.path.join(DATA_FOLDER, "houses.csv"))
df = df.set_index("house_id")

base_df = df.loc[base_ids]
meta_df = df.loc[meta_ids]
test_df = df.loc[test_ids]

features = ["bedrooms", "bathrooms", "area", "zipcode"]

X_rf_base = base_df[features].copy()
X_rf_meta = meta_df[features].copy()
X_rf_test = test_df[features].copy()

for data in [X_rf_base, X_rf_meta, X_rf_test]:
    data["zipcode"] = data["zipcode"].astype(str)

numeric_pipeline = make_pipeline(
    SimpleImputer(strategy="median")
)

categorical_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore")
)

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, ["bedrooms", "bathrooms", "area"]),
    ("cat", categorical_pipeline, ["zipcode"])
])

rf_model = make_pipeline(
    preprocessor,
    RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
)

rf_model.fit(X_rf_base, y_base)

rf_meta = rf_model.predict(X_rf_meta)
rf_test = rf_model.predict(X_rf_test)

# 6. Save predictions for Linear Regression
validation_results = pd.DataFrame({
    "house_id": meta_ids,
    "actual_price": y_meta,
    "cnn_prediction": cnn_meta,
    "rf_prediction": rf_meta
})

test_results = pd.DataFrame({
    "house_id": test_ids,
    "actual_price": y_test,
    "cnn_prediction": cnn_test,
    "rf_prediction": rf_test
})

validation_results.to_csv(
    os.path.join(PROCESSED, "fusion_train_predictions.csv"),
    index=False
)

test_results.to_csv(
    os.path.join(PROCESSED, "fusion_test_predictions.csv"),
    index=False
)

# 7. Save base models
cnn_model.save(os.path.join(PROCESSED, "fusion_cnn_model.keras"))

joblib.dump(
    rf_model,
    os.path.join(PROCESSED, "fusion_rf_model.joblib")
)

np.save(os.path.join(PROCESSED, "fusion_price_mean.npy"), price_mean)
np.save(os.path.join(PROCESSED, "fusion_price_std.npy"), price_std)

print("\nFusion preparation completed!")
print("Validation predictions: fusion_train_predictions.csv")
print("Test predictions: fusion_test_predictions.csv")
