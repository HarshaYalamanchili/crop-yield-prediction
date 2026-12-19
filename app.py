import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


st.set_page_config(
    page_title="Crop Yield Prediction",
    page_icon="🌾",
    layout="wide"
)


MODEL_FILE = Path(__file__).resolve().parent / "models" / "crop_yield_model.pkl"


data = joblib.load(MODEL_FILE)

model = data["model"]
model_columns = data["columns"]

districts = data["districts"]
soils = data["soils"]
crop_names = data["crop_names"]
season_names = data["season_names"]


crop_display_names = {
    "Bajra": "Bajra (Pearl Millet)",
    "Jowar": "Jowar (Sorghum)",
    "Wheat": "Wheat"
}

season_display_names = {
    "Kharif": "Kharif (Monsoon Season)",
    "Rabi": "Rabi (Winter Season)",
    "Other": "Other"
}

soil_display_names = {
    soil: soil.replace("_", " ").title()
    for soil in soils
}


st.title("🌾 Crop Yield Prediction System")

st.write(
    "Predict agricultural crop yield using "
    "Random Forest Machine Learning."
)

st.divider()


st.subheader("🌱 Crop Information")

col1, col2 = st.columns(2)


with col1:

    district = st.selectbox(
        "District",
        districts
    )

    crop = st.selectbox(
        "Crop",
        crop_names,
        format_func=lambda x: crop_display_names.get(x, x)
    )

    season = st.selectbox(
        "Agricultural Season",
        season_names,
        format_func=lambda x: season_display_names.get(x, x)
    )


with col2:

    soil = st.selectbox(
        "Soil Type",
        soils,
        format_func=lambda x: soil_display_names.get(x, x)
    )

    crop_year = st.number_input(
        "Crop Year",
        min_value=1990,
        max_value=2035,
        value=2025,
        step=1
    )

    area_acres = st.number_input(
        "Cultivated Area (acres)",
        min_value=0.01,
        value=10.0,
        step=0.5
    )


st.divider()


st.subheader("🌦️ Weather Information")


col1, col2, col3 = st.columns(3)


with col1:

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=-10.0,
        max_value=60.0,
        value=25.0,
        step=0.1
    )


with col2:

    rainfall = st.number_input(
        "Rainfall / Precipitation (mm)",
        min_value=0.0,
        max_value=5000.0,
        value=800.0,
        step=10.0
    )


with col3:

    humidity = st.number_input(
        "Humidity (%)",
        min_value=0.0,
        max_value=100.0,
        value=60.0,
        step=1.0
    )


st.divider()


st.info(
    "The model predicts yield in tonnes/hectare. "
    "The application converts it to kg/acre and calculates "
    "total production for the selected cultivated area."
)


if st.button(
    "🌾 Predict Crop Yield",
    use_container_width=True
):

    area_hectares = area_acres / 2.47105


    input_data = pd.DataFrame(
        0,
        index=[0],
        columns=model_columns
    )


    if "Crop_Year" in input_data.columns:
        input_data["Crop_Year"] = crop_year


    if "Temperature" in input_data.columns:
        input_data["Temperature"] = temperature


    if "Precipitaion" in input_data.columns:
        input_data["Precipitaion"] = rainfall


    if "Humidity" in input_data.columns:
        input_data["Humidity"] = humidity


    district_column = "District:" + district

    if district_column in input_data.columns:
        input_data[district_column] = 1


    soil_column = "Soil_type:" + soil

    if soil_column in input_data.columns:
        input_data[soil_column] = 1


    crop_column = "Crop:" + crop

    if crop_column in input_data.columns:
        input_data[crop_column] = 1


    season_column = "Season:" + season

    if season_column in input_data.columns:
        input_data[season_column] = 1


    prediction_tonnes_per_hectare = model.predict(
        input_data
    )[0]


    if prediction_tonnes_per_hectare < 0:
        prediction_tonnes_per_hectare = 0


    yield_kg_per_hectare = (
        prediction_tonnes_per_hectare * 1000
    )


    yield_kg_per_acre = (
        yield_kg_per_hectare / 2.47105
    )


    total_production_kg = (
        yield_kg_per_acre * area_acres
    )


    total_production_tonnes = (
        total_production_kg / 1000
    )


    st.success(
        "Prediction completed successfully!"
    )


    st.subheader("🌾 Prediction Result")


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Predicted Yield",
            f"{yield_kg_per_acre:,.2f} kg/acre"
        )


    with col2:

        st.metric(
            "Yield per Hectare",
            f"{prediction_tonnes_per_hectare:,.2f} tonnes/ha"
        )


    with col3:

        st.metric(
            "Total Production",
            f"{total_production_tonnes:,.2f} tonnes"
        )


    st.divider()


    st.subheader("📋 Input Summary")


    summary = pd.DataFrame({
        "Parameter": [
            "District",
            "Crop",
            "Season",
            "Soil Type",
            "Crop Year",
            "Cultivated Area",
            "Area in Hectares",
            "Temperature",
            "Rainfall",
            "Humidity"
        ],

        "Value": [
            district,
            crop_display_names.get(crop, crop),
            season_display_names.get(season, season),
            soil_display_names.get(soil, soil),
            str(int(crop_year)),
            f"{area_acres:,.2f} acres",
            f"{area_hectares:,.2f} hectares",
            f"{temperature:.1f} °C",
            f"{rainfall:,.2f} mm",
            f"{humidity:.1f} %"
        ]
    })


    st.table(summary)


    st.info(
        f"For {area_acres:,.2f} acres of "
        f"{crop_display_names.get(crop, crop)}, "
        f"during {season_display_names.get(season, season)}, "
        f"the estimated production is approximately "
        f"{total_production_tonnes:,.2f} tonnes."
    )


st.divider()


st.caption(
    "Machine Learning Model: Random Forest Regression"
)

st.caption(
    "Target: Crop Yield in tonnes/hectare"
)

st.caption(
    "Predictions are estimates and may vary depending "
    "on actual field conditions."
)