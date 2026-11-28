
import numpy as np
from sklearn.model_selection import train_test_split
import os

# 1. تحديد مجلد البيانات
DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

# 2. تحميل البيانات
X = np.load(os.path.join(DATA_FOLDER, "images.npy"))
y = np.load(os.path.join(DATA_FOLDER, "prices.npy"))
house_ids = np.load(os.path.join(DATA_FOLDER, "house_ids.npy"))

# 3. تقسيم البيانات حسب معرّفات المنازل
train_ids, test_ids = train_test_split(
    house_ids,
    test_size=0.2,
    random_state=42
)

# 4. تحديد الصور والأسعار لكل مجموعة
train_mask = np.isin(house_ids, train_ids)
test_mask = np.isin(house_ids, test_ids)

X_train = X[train_mask]
X_test = X[test_mask]

y_train = y[train_mask]
y_test = y[test_mask]

# 5. حفظ بيانات التدريب والاختبار
np.save(os.path.join(DATA_FOLDER, "X_train.npy"), X_train)
np.save(os.path.join(DATA_FOLDER, "X_test.npy"), X_test)

np.save(os.path.join(DATA_FOLDER, "y_train.npy"), y_train)
np.save(os.path.join(DATA_FOLDER, "y_test.npy"), y_test)

np.save(os.path.join(DATA_FOLDER, "train_ids.npy"), house_ids[train_mask])
np.save(os.path.join(DATA_FOLDER, "test_ids.npy"), house_ids[test_mask])

# 6. عرض النتائج
print("===== DATA SPLIT RESULTS =====")
print("Training images:", X_train.shape)
print("Testing images:", X_test.shape)

print("Training prices:", y_train.shape)
print("Testing prices:", y_test.shape)

print("Training houses:", len(train_ids))
print("Testing houses:", len(test_ids))

print("\nData split completed successfully!")
