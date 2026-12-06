# Crop Yield Forecasting for Indian States

A regression project estimating historical state-level crop yield using crop, season, state, year and planned cultivated area. Production is excluded because it is directly related to yield. Observed rainfall, fertiliser and pesticide use are also excluded because they may not be available before harvest.

## Dataset and evaluation

The [Kaggle dataset](https://www.kaggle.com/datasets/akshatgupta7/crop-yield-in-indian-states-dataset) contains 19,689 records from 1997–2020. The local experiment used 17,510 training observations through 2017 and 2,179 test observations from 2018–2020. Five chronological validation folds were used for model selection.

| Model | Validation MAE |
|---|---:|
| Median baseline | 82.6346 |
| Ridge | 63.2854 |
| Random Forest | 13.3299 |
| XGBoost | 12.1977 |

Selected XGBoost held-out results: MAE 11.7157, RMSE 155.3012, R² 0.9665. These are local experiment results, not evidence of future-year performance. Coconut has particularly large errors (MAE 1217.76); pooled metrics mix crop-specific scales. The earlier production-dependent experiment is not comparable.

## Run locally

Use Python 3.11 or newer with compatible dependencies. Download the original CSV from Kaggle and place it at data/raw/crop_yield.csv.

```bash
pip install -r requirements.txt
python src/forecast.py data/raw/crop_yield.csv
streamlit run app/app.py
```

The training script generates models/forecast/pipeline.joblib and metrics.json. The app uses only the five forecasting inputs. The raw dataset is not redistributed. The committed training script includes imputation, so exact reproduction of the local experiment may differ.

## Limitations

State-level estimates are not field-level agronomic forecasts. Planned area must be known; weather, soil and management conditions are omitted. Years beyond 2020 are unvalidated. Historical notebooks and scripts document the earlier retrospective experiment and should not be used to train the forecasting app.

