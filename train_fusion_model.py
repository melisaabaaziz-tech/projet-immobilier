
import os
import joblib
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# 1. Paths
PROCESSED = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

# 2. Load predictions:
train_df = pd.read_csv(
    os.path.join(PROCESSED, "fusion_train_predictions.csv")
)

test_df = pd.read_csv(
    os.path.join(PROCESSED, "fusion_test_predictions.csv")
)

# 3. Check data
features = ["cnn_prediction", "rf_prediction"]

X_train = train_df[features]
y_train = train_df["actual_price"]

X_test = test_df[features]
y_test = test_df["actual_price"]

print("Fusion training samples:", len(X_train))
print("Fusion testing samples:", len(X_test))

# 4. Train Linear Regression
fusion_model = LinearRegression()

fusion_model.fit(X_train, y_train)

print("\nLinear Regression training completed!")

# 5. Predict final prices
fusion_predictions = fusion_model.predict(X_test)

# 6. Evaluate Fusion model
mae = mean_absolute_error(y_test, fusion_predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, fusion_predictions)
)

r2 = r2_score(y_test, fusion_predictions)

print("\n===== MULTIMODAL FUSION RESULTS =====")
print("MAE:", round(mae, 2), "USD")
print("RMSE:", round(rmse, 2), "USD")
print("R2 Score:", round(r2, 4))

# 7. Show learned coefficients
print("\n===== LINEAR REGRESSION PARAMETERS =====")
print("CNN coefficient:", round(fusion_model.coef_[0], 4))
print("RF coefficient:", round(fusion_model.coef_[1], 4))
print("Intercept:", round(fusion_model.intercept_, 2))

# 8. Compare individual models on the SAME test set
cnn_mae = mean_absolute_error(
    y_test, test_df["cnn_prediction"]
)

rf_mae = mean_absolute_error(
    y_test, test_df["rf_prediction"]
)

print("\n===== MAE COMPARISON =====")
print("CNN MAE:", round(cnn_mae, 2), "USD")
print("Random Forest MAE:", round(rf_mae, 2), "USD")
print("Fusion MAE:", round(mae, 2), "USD")

# 9. Save final predictions
results = pd.DataFrame({
    "house_id": test_df["house_id"],
    "actual_price": y_test,
    "cnn_prediction": test_df["cnn_prediction"],
    "rf_prediction": test_df["rf_prediction"],
    "fusion_prediction": fusion_predictions
})

results.to_csv(
    os.path.join(PROCESSED, "fusion_final_predictions.csv"),
    index=False
)

# 10. Save fusion model
joblib.dump(
    fusion_model,
    os.path.join(PROCESSED, "linear_regression_fusion.joblib")
)

print("\nFusion model saved successfully!")
print("Final predictions saved in fusion_final_predictions.csv")
