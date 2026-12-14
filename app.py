import streamlit as st
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from datetime import date

st.set_page_config(
    page_title="Inventory Planner",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_resource
def load_artifacts():
    model = load_model("ann_sales_model.keras")
    preprocessor = joblib.load("preprocessor.pkl")
    y_scaler = joblib.load("y_scaler.pkl")
    return model, preprocessor, y_scaler

model, preprocessor, y_scaler = load_artifacts()

families = [
    "AUTOMOTIVE", "BABY CARE", "BEAUTY", "BEVERAGES", "BOOKS",
    "BREAD/BAKERY", "CELEBRATION", "CLEANING", "DAIRY", "DELI",
    "EGGS", "FROZEN FOODS", "GROCERY I", "GROCERY II", "HARDWARE",
    "HOME AND KITCHEN I", "HOME AND KITCHEN II", "HOME APPLIANCES",
    "HOME CARE", "LADIESWEAR", "LAWN AND GARDEN", "LINGERIE",
    "LIQUOR,WINE,BEER", "MAGAZINES", "MEATS", "PERSONAL CARE",
    "PET SUPPLIES", "PLAYERS AND ELECTRONICS", "POULTRY",
    "PREPARED FOODS", "PRODUCE", "SCHOOL AND OFFICE SUPPLIES",
    "SEAFOOD"
]


def predict_demand(features_df):
    """Run the saved preprocessing and ANN pipeline and return demand in original units."""
    processed = preprocessor.transform(features_df).astype("float32")
    pred_scaled = model.predict(processed, verbose=0)
    predictions = y_scaler.inverse_transform(pred_scaled).reshape(-1)
    return predictions.clip(min=0)

# Sidebar slicers
st.sidebar.title("Dashboard Slicers")
st.sidebar.caption("Choose the forecast context")
forecast_date = st.sidebar.date_input("Forecast date", value=date(2017, 8, 16), key="forecast_date")
store_nbr = st.sidebar.selectbox("Store", options=list(range(1, 55)), index=0, key="store_nbr")
family = st.sidebar.selectbox("Product family", options=families, index=families.index("BEVERAGES"), key="family")
safety_buffer = st.sidebar.select_slider(
    "Safety stock buffer",
    options=[0.05, 0.10, 0.15, 0.20, 0.25],
    value=0.10,
    format_func=lambda x: f"{int(x * 100)}%",
    key="safety_buffer",
)
st.sidebar.divider()
st.sidebar.caption("These slicers set the inputs for one demand forecast.")

st.title("Inventory Planner")

# Compact side-by-side input layout
with st.form("forecast_form", clear_on_submit=False):
    left, right = st.columns(2, gap="large")

    with left:
        st.subheader("Forecast & Promotion")
        st.write(f"**Date:** {forecast_date.strftime('%d %b %Y')}  ·  **Store:** {store_nbr}")
        st.write(f"**Product family:** {family}")
        onpromotion = st.number_input(
            "Products on promotion", min_value=0, value=0, step=1,
            help="Number of items in this product family on promotion."
        )
        current_stock = st.number_input(
            "Current available inventory (units)", min_value=0.0, value=200.0, step=10.0,
            help="Enter the quantity currently available for the selected store and product family."
        )

    with right:
        st.subheader("Recent Sales History")
        r1, r2 = st.columns(2)
        with r1:
            lag_7 = st.number_input("Sales 7 days ago", min_value=0.0, value=100.0, step=10.0)
            rolling_mean_7 = st.number_input("7-day average sales", min_value=0.0, value=100.0, step=10.0)
        with r2:
            lag_14 = st.number_input("Sales 14 days ago", min_value=0.0, value=100.0, step=10.0)
            rolling_mean_30 = st.number_input("30-day average sales", min_value=0.0, value=100.0, step=10.0)

    st.divider()
    submitted = st.form_submit_button("Predict demand", type="primary", use_container_width=True)


if submitted:
    d = pd.Timestamp(forecast_date)
    day_of_week = d.dayofweek
    input_df = pd.DataFrame([{
        "onpromotion": onpromotion,
        "year": d.year,
        "month": d.month,
        "day": d.day,
        "day_of_week": day_of_week,
        "is_weekend": int(day_of_week >= 5),
        "week_of_year": int(d.isocalendar().week),
        "lag_7": lag_7,
        "lag_14": lag_14,
        "rolling_mean_7": rolling_mean_7,
        "rolling_mean_30": rolling_mean_30,
        "store_nbr": int(store_nbr),
        "family": family,
    }])

    try:
        predicted_demand = float(predict_demand(input_df)[0])
        planned_stock = predicted_demand * (1 + safety_buffer)
        safety_quantity = planned_stock - predicted_demand
        potential_unsold = max(float(current_stock) - predicted_demand, 0.0)
        stock_gap = planned_stock - float(current_stock)

        if current_stock < predicted_demand:
            status = "Potential stock shortage"
            recommendation = (
                f"Consider replenishing about {max(stock_gap, 0):,.1f} units to reach the planned stock target."
            )
        elif current_stock <= planned_stock:
            status = "Stock near target"
            recommendation = "Current stock is close to the planned level. Monitor sales and replenish as needed."
        else:
            status = "Potential excess inventory"
            recommendation = (
                f"Current stock is {potential_unsold:,.1f} units above forecast demand. "
                "Consider reducing the next order or using promotions if stock is nearing expiry."
            )

        # Forecast demand for each product family using the same date/store/context.
        family_inputs = pd.concat([input_df] * len(families), ignore_index=True)
        family_inputs["family"] = families
        family_predictions = predict_demand(family_inputs)
        family_summary = pd.DataFrame({
            "Product family": [f.title() for f in families],
            "Predicted demand (units)": family_predictions,
        }).sort_values("Predicted demand (units)", ascending=False).head(10)

        st.session_state["forecast_result"] = {
            "family": family,
            "store_nbr": int(store_nbr),
            "forecast_date": forecast_date,
            "predicted_demand": predicted_demand,
            "planned_stock": planned_stock,
            "safety_quantity": safety_quantity,
            "safety_buffer": safety_buffer,
            "current_stock": float(current_stock),
            "potential_unsold": potential_unsold,
            "stock_gap": stock_gap,
            "status": status,
            "recommendation": recommendation,
            "family_summary": family_summary,
        }
    except Exception as e:
        st.error(f"Prediction failed: {e}")
        st.warning(
            "Check that the saved model, preprocessor, and target scaler were created "
            "from the same training run and feature columns."
        )

result = st.session_state.get("forecast_result")
st.subheader("Forecast Dashboard")
if result:
    st.caption(
        f"Latest forecast: {result['family'].title()} · Store {result['store_nbr']} · "
        f"{result['forecast_date'].strftime('%d %b %Y')}"
    )
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Predicted demand", f"{result['predicted_demand']:,.1f} units")
    metric2.metric("Planned stock target", f"{result['planned_stock']:,.1f} units", f"+{result['safety_quantity']:,.1f} buffer")
    metric3.metric("Current inventory", f"{result['current_stock']:,.1f} units")
    metric4.metric("Potential unsold", f"{result['potential_unsold']:,.1f} units", help="Estimate: current inventory minus predicted demand, floored at zero. Not confirmed waste.")

    if result["status"] == "Potential stock shortage":
        st.warning(f"**Inventory status:** {result['status']}\n\n{result['recommendation']}")
    elif result["status"] == "Potential excess inventory":
        st.warning(f"**Inventory status:** {result['status']}\n\n{result['recommendation']}")
    else:
        st.success(f"**Inventory status:** {result['status']}\n\n{result['recommendation']}")

    st.markdown("#### Stock vs forecast")
    stock_chart = pd.DataFrame({
        "Quantity (units)": [result["current_stock"], result["predicted_demand"], result["planned_stock"]]
    }, index=["Current inventory", "Predicted demand", "Planned stock target"])
    st.bar_chart(stock_chart, use_container_width=True)

else:
    preview1, preview2, preview3, preview4 = st.columns(4)
    preview1.metric("Predicted demand", "—")
    preview2.metric("Planned stock target", "—")
    preview3.metric("Current inventory", "Enter above")
    preview4.metric("Potential unsold", "—")
    st.caption("Set the slicers, enter recent sales and current inventory, then select Predict demand.")
