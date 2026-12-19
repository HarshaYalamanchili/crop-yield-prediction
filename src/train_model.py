import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET = BASE_DIR / "data" / "Final_Data.csv"
MODEL_FILE = BASE_DIR / "models" / "crop_yield_model.pkl"

MODEL_FILE.parent.mkdir(exist_ok=True)

raw = pd.read_csv(DATASET)

raw.columns = [
    str(column).strip().replace("ï»¿", "")
    for column in raw.columns
]

raw = raw.loc[:, ~raw.columns.duplicated()].copy()

columns = raw.columns.tolist()

crop_columns = [
    column
    for column in columns
    if column.startswith("Crop:")
]

season_columns = [
    column
    for column in columns
    if column.startswith("Season:")
]

district_columns = [
    column
    for column in columns
    if column.startswith("District:")
]

soil_columns = [
    column
    for column in columns
    if column.startswith("Soil_type:")
]


def get_active_category(row, category_columns):
    for column in category_columns:
        value = pd.to_numeric(row[column], errors="coerce")

        if pd.notna(value) and float(value) == 1:
            return column.split(":", 1)[1].lstrip("_").strip()

    return "Other"


def get_season(row):
    active_seasons = []

    for column in season_columns:
        value = pd.to_numeric(row[column], errors="coerce")

        if pd.notna(value) and float(value) == 1:
            season_name = column.split(":", 1)[1].lstrip("_").strip()
            active_seasons.append(season_name)

    if "Kharif" in active_seasons:
        return "Kharif"

    if "Rabi" in active_seasons:
        return "Rabi"

    return "Other"


raw["Crop_Name"] = raw.apply(
    lambda row: get_active_category(row, crop_columns),
    axis=1
)

raw["Season_Name"] = raw.apply(
    get_season,
    axis=1
)


raw["Area"] = pd.to_numeric(
    raw["Area"],
    errors="coerce"
)

raw["Production"] = pd.to_numeric(
    raw["Yield"],
    errors="coerce"
)


raw["Yield_tonnes_per_hectare"] = (
    raw["Production"] / raw["Area"]
)


raw = raw[
    raw["Area"].notna() &
    raw["Production"].notna() &
    (raw["Area"] > 0)
].copy()


feature_columns = [
    "Crop_Year",
    "Temperature",
    "Precipitaion",
    "Humidity"
]

X = raw[
    feature_columns +
    district_columns +
    soil_columns
].copy()


crop_encoded = pd.get_dummies(
    raw["Crop_Name"],
    prefix="Crop",
    dtype=int
)

season_encoded = pd.get_dummies(
    raw["Season_Name"],
    prefix="Season",
    dtype=int
)


X = pd.concat(
    [
        X.reset_index(drop=True),
        crop_encoded.reset_index(drop=True),
        season_encoded.reset_index(drop=True)
    ],
    axis=1
)


X = X.apply(
    pd.to_numeric,
    errors="coerce"
)

X = X.fillna(0)


y = pd.to_numeric(
    raw["Yield_tonnes_per_hectare"],
    errors="coerce"
)


valid = (
    y.notna() &
    np.isfinite(y)
)

X = X.loc[valid].reset_index(drop=True)
y = y.loc[valid].reset_index(drop=True)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


predictions = model.predict(X_test)


mae = mean_absolute_error(
    y_test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

r2 = r2_score(
    y_test,
    predictions
)


print("=" * 50)
print("CROP YIELD PREDICTION MODEL")
print("=" * 50)

print()

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print()

print("Crop types:")
print(sorted(raw["Crop_Name"].unique()))

print()

print("Seasons:")
print(sorted(raw["Season_Name"].unique()))

print()

print("Yield Unit: tonnes/hectare")

print()

print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)
print("R2 Percentage:", r2 * 100)

print()

print("Minimum Yield:", y.min(), "tonnes/hectare")
print("Maximum Yield:", y.max(), "tonnes/hectare")
print("Average Yield:", y.mean(), "tonnes/hectare")

print()


joblib.dump(
    {
        "model": model,
        "columns": X.columns.tolist(),
        "target_unit": "tonnes/hectare",
        "crop_names": sorted(raw["Crop_Name"].unique()),
        "season_names": sorted(raw["Season_Name"].unique()),
        "districts": sorted([
            column.replace("District:", "").strip()
            for column in district_columns
        ]),
        "soils": sorted([
            column.replace("Soil_type:", "").strip()
            for column in soil_columns
        ])
    },
    MODEL_FILE
)


print("Model saved as:", MODEL_FILE)
print("=" * 50)