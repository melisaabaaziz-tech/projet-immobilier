
import os
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1  Paths
PROCESSED = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

# 2. Load test data
X_test = np.load(os.path.join(PROCESSED, "X_test.npy"))
y_test = np.load(os.path.join(PROCESSED, "y_test.npy"))
y_train = np.load(os.path.join(PROCESSED, "y_train.npy"))
test_ids = np.load(os.path.join(PROCESSED, "test_ids.npy"))

# 3. Load improved model
model = tf.keras.models.load_model(
    os.path.join(PROCESSED, "cnn_improved_model.keras")
)

# 4. Load normalization values
price_mean = np.load(
    os.path.join(PROCESSED, "cnn_improved_price_mean.npy")
).item()

price_std = np.load(
    os.path.join(PROCESSED, "cnn_improved_price_std.npy")
).item()

# 5. Predict
predictions_scaled = model.predict(X_test, verbose=1).flatten()

predictions = predictions_scaled * price_std + price_mean

# 6. Evaluate
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n===== IMPROVED CNN RESULTS =====")
print("MAE:", round(mae, 2), "USD")
print("RMSE:", round(rmse, 2), "USD")
print("R2 Score:", round(r2, 4))

# 7. Show first 10 predictions
print("\n===== FIRST 10 PREDICTIONS =====")

for i in range(min(10, len(y_test))):
    print(
        f"House ID {test_ids[i]} | "
        f"Actual: {y_test[i]:.2f} USD | "
        f"Predicted: {predictions[i]:.2f} USD"
    )

# 8. Save predictions
results = pd.DataFrame({
    "house_id": test_ids,
    "actual_price": y_test,
    "cnn_improved_prediction": predictions
})

results.to_csv(
    os.path.join(PROCESSED, "cnn_improved_predictions.csv"),
    index=False
)

print("\nImproved CNN predictions saved successfully!")
