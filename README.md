# 🌾 Crop Yield Prediction System

A machine learning web app that predicts crop yield for Maharashtra districts from weather, soil, season and crop details. It uses a **Random Forest Regression** model and an interactive **Streamlit** interface.

## Features

- Predicts yield for **Bajra (Pearl Millet), Jowar (Sorghum) and Wheat**
- Inputs: district, crop, season, soil type, crop year, cultivated area, temperature, rainfall and humidity
- Converts the model's output (tonnes/hectare) into **kg/acre**
- Estimates **total production** for the farmer's field size
- Shows a summary table of all inputs alongside the result

## Dataset

`Final_Data.csv` contains **1,345 records** of crop data from **30 districts of Maharashtra (1997–2014)**:

| Column group | Description |
|---|---|
| `Crop_Year` | Year of cultivation |
| `Area` | Cultivated area (hectares) |
| `Yield` | Total production (tonnes). Yield per hectare is computed as `Yield / Area` |
| `Temperature`, `Precipitaion`, `Humidity` | Weather conditions |
| `Soil_type:*` | One-hot encoded soil type (chalky, clay, loamy, peaty, sandy, silt, silty) |
| `District:*` | One-hot encoded district |
| `Crop:*`, `Season:*` | One-hot encoded crop and season |

## Model Performance

Random Forest Regressor (300 trees), 80/20 train-test split:

| Metric | Value |
|---|---|
| R² score | **0.73** |
| Mean Absolute Error | 0.19 tonnes/hectare |
| Root Mean Squared Error | 0.25 tonnes/hectare |
| Training / test samples | 1,076 / 269 |

## Tech Stack

- **Python**
- **Pandas, NumPy**: data cleaning and feature engineering
- **Scikit-learn**: Random Forest Regression and evaluation metrics
- **Joblib**: model serialization
- **Streamlit**: web interface

## Project Structure

```
crop-yield-prediction/
├── app.py                    # Streamlit web app (entry point)
├── src/
│   └── train_model.py        # Preprocessing, training and evaluation
├── data/
│   └── Final_Data.csv        # Dataset
├── models/
│   └── crop_yield_model.pkl  # Trained Random Forest model
├── requirements.txt
├── LICENSE
├── .gitignore
└── README.md
```

## How to Run

```bash
# 1. Clone the repository
git clone https://github.com/HarshaYalamanchili/crop-yield-prediction.git
cd crop-yield-prediction

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Retrain the model; saves to models/crop_yield_model.pkl
python src/train_model.py

# 4. Start the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> If you see an error loading the model (usually caused by a different scikit-learn version), run `python src/train_model.py` once to regenerate it.

## How It Works

1. `src/train_model.py` reads the dataset, decodes the one-hot crop and season columns, and computes yield as production ÷ area.
2. Weather, year, district and soil features are combined with re-encoded crop and season features.
3. A Random Forest Regressor is trained and evaluated, then saved with its feature columns to `models/crop_yield_model.pkl`.
4. `app.py` loads the model, builds a feature row from the user's inputs and predicts yield in tonnes/hectare. It then converts the result to kg/acre and total production.

## Author

**Harsha Vardhan Yalamanchili**, B.Tech CSE, SRM University AP
[GitHub](https://github.com/HarshaYalamanchili) · [LinkedIn](https://www.linkedin.com/in/harsha-yalamanchili31)
