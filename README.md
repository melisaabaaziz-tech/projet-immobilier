# Multimodal House Price Prediction

## 1. Project Overview

This project aims to estimate house prices using a multimodal machine learning approach that combines visual and numerical information.

It uses three main components:

- **Convolutional Neural Network (CNN):** extracts visual features from house images and predicts house prices.
- **Random Forest:** predicts house prices using numerical attributes.
- **Fusion Model:** combines the predictions of the CNN and Random Forest to produce a final house-price estimate.

## 2. Dataset

The project uses house-price data and a visual house dataset.

The visual dataset, *Houses Dataset*, contains 535 houses. Each house is represented by four images:
- Bedroom
- Bathroom
- Kitchen
- Frontal view

It also contains information such as the number of bedrooms, number of bathrooms, area, zipcode, and price.

**CNN image input:** The current CNN data-preparation script uses the frontal image of each house.

Dataset paper:

Ahmed, E. H., and Moustafa, M. (2016). *House Price Estimation from Visual and Textual Features*. arXiv:1609.08399.

Paper: https://arxiv.org/abs/1609.08399

## 3. Project Structure

```text
projet-immobilier/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── ...
│
├── src/
│
├── check_cnn_data.py
├── prepare_cnn_data.py
├── split_cnn_data.py
├── train_cnn.py
├── train_cnn_improved.py
├── evaluate_cnn.py
├── evaluate_cnn_improved.py
├── random_forest.py
├── train_random_forest_same_dataset.py
├── train_base_models_for_fusion.py
├── train_fusion_model.py
├── random_forest_model.pkl
│
└── README.md
```

## 4. Technologies

- Python
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- Pillow
- Matplotlib

## 5. Installation

Install the required Python libraries:

```bash
pip install numpy pandas scikit-learn tensorflow pillow tqdm matplotlib
```

## 6. CNN Dataset Preparation

Place the downloaded Houses Dataset in the following directory:

```text
data/row/houses_dataset/
```

The directory should contain:
- `cnn_dataset.csv`
- `images/`

Then run:

```bash
python prepare_cnn_data.py
python split_cnn_data.py
```

These scripts prepare the house images, prices, and house identifiers, then split the data into training and testing sets.

## 7. Model Training

Train the CNN model:

```bash
python train_cnn.py
```

The repository also contains scripts for improved CNN training, Random Forest training, model evaluation, and prediction fusion.

## 8. Evaluation

The models can be evaluated using regression metrics such as:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

The final objective is to compare the individual models with the combined multimodal model.

## 9. Team Project

This project was developed collaboratively as an academic project.

## 10. References

Ahmed, E. H., and Moustafa, M. (2016). *House Price Estimation from Visual and Textual Features*. Proceedings of the 8th International Joint Conference on Computational Intelligence (IJCCI 2016), pages 62–68. DOI: 10.5220/0006040700620068.
