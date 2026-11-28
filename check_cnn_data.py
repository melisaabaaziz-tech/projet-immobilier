
import numpy as np
import os

DATA_FOLDER = os.path.join(
    "data", "row", "houses_dataset", "processed"
)

images = np.load(os.path.join(DATA_FOLDER, "images.npy"))
prices = np.load(os.path.join(DATA_FOLDER, "prices.npy"))
house_ids = np.load(os.path.join(DATA_FOLDER, "house_ids.npy"))

print("===== CNN DATA CHECK =====")

print("Images shape:", images.shape)
print("Prices shape:", prices.shape)
print("House IDs shape:", house_ids.shape)

print("\nFirst image:")
print("Minimum pixel value:", images[0].min())
print("Maximum pixel value:", images[0].max())

print("\nFirst 5 prices:", prices[:5])
print("First 5 house IDs:", house_ids[:5])

print("\nAll files loaded successfully!")
