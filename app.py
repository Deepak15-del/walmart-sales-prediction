import streamlit as st
import pandas as pd
import numpy as np
import pickle

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Walmart Weekly Sales Prediction",
    page_icon="🛒",
    layout="centered"
)

# --------------------------------------------------
# Load Model & Preprocessor
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("processor.pkl", "rb") as f:
        processor = pickle.load(f)
    return model, processor

model, processor = load_artifacts()

# --------------------------------------------------
# App Title
# --------------------------------------------------
st.title("🛒 Walmart Weekly Sales Prediction")
st.markdown(
    "Predict **Weekly Sales** using a trained **XGBoost Regressor** model."
)

st.divider()

# --------------------------------------------------
# User Input Section
# --------------------------------------------------
st.subheader("📌 Enter Store & Date Information")

store = st.number_input(
    "Store Number",
    min_value=1,
    step=1
)

date = st.date_input(
    "Select Date",
    min_value=pd.to_datetime("2010-02-05"),
    max_value=pd.to_datetime("2012-10-26")
)


holiday_flag = st.selectbox(
    "Holiday Week",
    options=[0, 1],
    format_func=lambda x: "Yes" if x == 1 else "No"
)

temperature = st.number_input(
    "Temperature (°F)",
    value=70.0
)

fuel_price = st.number_input(
    "Fuel Price ($)",
    value=3.5
)

cpi = st.number_input(
    "CPI",
    value=200.0
)

unemployment = st.number_input(
    "Unemployment Rate (%)",
    value=7.0
)

# --------------------------------------------------
# Feature Engineering (MATCH TRAINING)
# --------------------------------------------------
year = date.year
month = date.month
week = int(date.isocalendar()[1])

# --------------------------------------------------
# Create Input DataFrame
# --------------------------------------------------
input_data = pd.DataFrame({
    "Store": [store],
    "Holiday_Flag": [holiday_flag],
    "Temperature": [temperature],
    "Fuel_Price": [fuel_price],
    "CPI": [cpi],
    "Unemployment": [unemployment],
    "Year": [year],
    "Month": [month],
    "Week": [week]
})

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("🔮 Predict Weekly Sales"):
    try:
        input_transformed = processor.transform(input_data)

        prediction_log = model.predict(input_transformed)

        # ML safety limits
        prediction_log = np.clip(prediction_log, 5, 14)

        prediction = np.expm1(prediction_log)

        # Business constraint
        prediction = np.clip(prediction, 10_000, 3_000_000)

        st.success(f"💰 Predicted Weekly Sales: ₹ {prediction[0]:,.2f}")

        st.info(
            "ℹ️ Prediction constrained using historical Walmart data "
            "(2010–2012) to avoid unrealistic values."
        )

    except Exception as e:
        st.error("❌ Prediction failed.")
        st.exception(e)



# --------------------------------------------------
# Footer
# --------------------------------------------------
st.divider()
st.caption("📊 Walmart Sales Forecasting | Streamlit App")
