# 🌾 Crop Yield Prediction for Indian States

## Problem Statement

Predicting crop yield is critical for food security planning, agricultural policy, and helping farmers make informed decisions about what to grow and where. India, with its diverse geography and climate, faces significant variability in crop production across states and seasons. This project builds a machine learning model that predicts crop yield using historical data from 1997 to 2020, covering factors like rainfall, fertilizer usage, pesticide application, and cultivated area. The goal is to demonstrate how data-driven approaches can support agricultural decision-making at the state level.

## Dataset

- **Source**: [Crop Yield in Indian States Dataset](https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset) (Kaggle)
- **Coverage**: 27 Indian states + 3 Union Territories, 1997–2020
- **Original size**: 19,689 rows × 10 columns
- **Columns**: `Crop`, `Crop_Year`, `Season`, `State`, `Area`, `Production`, `Annual_Rainfall`, `Fertilizer`, `Pesticide`, `Yield`

After cleaning and filtering to the top 8 crops by frequency (Rice, Maize, Moong, Urad, Groundnut, Sesamum, Potato, Sugarcane), the working dataset has **6,276 rows**.

## Methodology

### Data Cleaning
1. Stripped whitespace from categorical columns (Season had trailing spaces)
2. Filtered to 8 major crops to ensure sufficient data density per group
3. Removed rows with zero yield (12 rows)
4. Capped outliers at the 99th percentile per crop to handle extreme values while preserving legitimate crop-specific yield scales

### Feature Engineering
- **Label encoding** for Crop (8 categories), Season (6), and State (30) — tree-based models handle ordinal encoding well, and one-hot encoding would create 30+ sparse columns
- **Log-transform** of Area, Production, Fertilizer, and Pesticide (all heavily right-skewed)
- Sanity check: verified Yield ≈ Production / Area and flagged mismatches

### Models Trained
Three models were compared using a **chronological train/test split** (train: 1997–2017, test: 2018–2020) — not a random split, since we want the model to generalize to future years:

1. **Linear Regression** — baseline
2. **Random Forest** — with RandomizedSearchCV (20 iterations, 5-fold TimeSeriesSplit)
3. **XGBoost** — with RandomizedSearchCV (20 iterations, 5-fold TimeSeriesSplit)

## Results

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Linear Regression | 10.6124 | 7.0371 | 0.6498 |
| Random Forest | 4.2136 | 1.2039 | 0.9448 |
| **XGBoost (best)** | **2.6373** | **1.1111** | **0.9784** |

The XGBoost model explains **97.8% of the variance** in crop yield on the held-out test set (2018–2020), with a mean absolute error of just 1.11 yield units.

### Key EDA Visualizations

#### Yield Trends by Crop (1997–2020)
![Yield trends showing upward trajectory for most crops](notebooks/figures/yield_trends_by_crop.png)

Most crops show a clear upward trend in yield over time, reflecting improved agricultural practices, better seed varieties, and increased input usage. Rice and Sugarcane show particularly steady growth.

#### Correlation Heatmap
![Correlation matrix of numeric features](notebooks/figures/correlation_heatmap.png)

Key observations:
- Fertilizer and Pesticide are highly correlated with Area (0.96–0.98), suggesting they scale with farm size
- Production has a moderate positive correlation with Yield (0.41)
- Rainfall has surprisingly weak correlations with all other variables

#### Feature Importance (XGBoost)
![Feature importance showing Crop type as the dominant predictor](notebooks/figures/feature_importance.png)

The top 3 most important features:
1. **Crop type** (39%) — different crops have fundamentally different yield scales
2. **Production (log)** (21%) — closely related to yield by definition
3. **Season** (13%) — growing season matters for productivity

## Interactive Demo App

The project includes a Streamlit web app where you can:
- Select a crop, state, and season from dropdowns
- Adjust rainfall, fertilizer, pesticide, and area with sliders
- Get an instant yield prediction with historical context
- View which features the model considers most important

### How to Launch

```bash
streamlit run app/app.py
```

The app will open at `http://localhost:8501`.

## Project Structure

```
crop-yield-prediction/
├── data/
│   ├── raw/                  # Original downloaded CSV
│   └── processed/            # Cleaned dataset (6,276 rows × 17 columns)
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory analysis notebook
│   └── figures/              # Saved EDA plots (4 PNGs)
├── src/
│   ├── data_prep.py          # Cleaning + feature engineering pipeline
│   ├── train.py              # Model training with hyperparameter tuning
│   ├── evaluate.py           # Evaluation + feature importance analysis
│   └── generate_eda_notebook.py  # Notebook generator script
├── models/
│   ├── best_model.pkl        # Saved XGBoost model
│   ├── scaler.pkl            # StandardScaler for feature scaling
│   ├── label_encoders.pkl    # Category-to-integer mappings
│   └── results.json          # Model comparison metrics
├── app/
│   └── app.py                # Streamlit demo application
├── requirements.txt          # Pinned dependencies
├── README.md                 # This file
└── .gitignore
```

## How to Run Locally

### Prerequisites
- Python 3.10+ (tested on 3.14)

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd crop-yield-prediction

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python src/data_prep.py      # Clean data → data/processed/
python src/train.py           # Train models → models/
python src/evaluate.py        # Evaluate → prints metrics + saves plots

# Launch the demo app
streamlit run app/app.py
```

### Reproducing Results
The pipeline is fully deterministic (random_state=42 throughout). Running the three scripts in order will reproduce the exact same model and metrics.

## Limitations

1. **State-level aggregation**: The data uses state-level averages, not field-level measurements. Real-world yield varies enormously within a state depending on soil type, irrigation, and microclimate. A production model would need district-level or even farm-level data.

2. **No satellite/remote sensing data**: Modern yield prediction systems incorporate NDVI (Normalized Difference Vegetation Index) from satellite imagery. A v2 could integrate NDVI data from Google Earth Engine or Sentinel-2 to capture crop health signals.

3. **Production as a feature**: Including `Production` as a predictor is somewhat circular since Yield ≈ Production / Area. However, it's kept because (a) the dataset provides it, and (b) the model still performs well on the test set where Production is observed, not predicted. In a true forecasting scenario, Production would not be available at prediction time.

4. **Limited temporal features**: The model uses Crop_Year as a feature but doesn't model seasonality, climate trends, or policy changes (e.g., subsidy programs) that could affect yield over time.

5. **Crop coverage**: Only 8 of 55 available crops are included. Expanding to more crops would require handling sparser data per group.

6. **No spatial features**: State is encoded as a category, but geographic proximity (latitude/longitude) or soil type data could improve predictions for underrepresented states.

## Future Work

- Add NDVI vegetation index from Google Earth Engine as a feature
- Use district-level data for finer granularity
- Implement SHAP waterfall plots for individual prediction explanations
- Build a forecasting mode that predicts yield *without* Production as input
- Deploy the Streamlit app to Streamlit Cloud or Hugging Face Spaces

## Tech Stack

- **Python** 3.14 | **pandas** 3.0.3 | **scikit-learn** 1.9.0 | **XGBoost** 3.4.1
- **matplotlib** 3.11.1 | **seaborn** 0.13.2 | **Plotly** 6.8.0
- **Streamlit** 1.61.1 | **SHAP** 0.52.0

## License

This project is for educational purposes. Dataset sourced from Kaggle under its terms of use.
