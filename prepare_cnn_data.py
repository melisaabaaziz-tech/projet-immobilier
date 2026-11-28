
import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

# =====================================
# 1. تحديد مسارات البيانات
# =====================================

DATA_FOLDER = os.path.join(
    "data",
    "row",
    "houses_dataset"
)

CSV_PATH = os.path.join(DATA_FOLDER, "cnn_dataset.csv")
OUTPUT_FOLDER = os.path.join(DATA_FOLDER, "processed")

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# =====================================
# 2. قراءة بيانات المنازل
# =====================================

df = pd.read_csv(CSV_PATH)

print("Number of houses:", len(df))

# =====================================
# 3. تحميل الصور ومعالجتها
# =====================================

images = []
prices = []
house_ids = []

for _, row in tqdm(df.iterrows(), total=len(df)):

    try:
        image_path = os.path.join(
    DATA_FOLDER, "images",
    f"{int(row['house_id'])}_frontal.jpg"
)

        image = Image.open(image_path)

        image = image.convert("RGB")
        image = image.resize((224, 224))

        image_array = np.array(image, dtype=np.uint8)

        images.append(image_array)
        prices.append(row["price"])
        house_ids.append(row["house_id"])

    except Exception as error:
        print("Error:", row["image_path"], error)

# =====================================
# 4. تحويل القوائم إلى NumPy Arrays
# =====================================

X = np.array(images, dtype=np.uint8)
y = np.array(prices, dtype=np.float32)
ids = np.array(house_ids)

# =====================================
# 5. حفظ النتائج
# =====================================

np.save(os.path.join(OUTPUT_FOLDER, "images.npy"), X)
np.save(os.path.join(OUTPUT_FOLDER, "prices.npy"), y)
np.save(os.path.join(OUTPUT_FOLDER, "house_ids.npy"), ids)

print("\nPreparation completed!")
print("Images shape:", X.shape)
print("Prices shape:", y.shape)
print("House IDs shape:", ids.shape)
print("Saved in:", OUTPUT_FOLDER)
