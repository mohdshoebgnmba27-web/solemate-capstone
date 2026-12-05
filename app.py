from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SoleMate Sales & Prediction App", layout="wide")
st.title("SoleMate Sales & Order Prediction App")

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "solemate_sales_dummy_500.csv")
bundle = joblib.load(base_dir / "model.joblib")
model = bundle["model"]
feature_cols = bundle["columns"]

# Sidebar filters
st.sidebar.header("Filter Data")
cities = ["All"] + sorted(df["city"].unique().tolist())
categories = ["All"] + sorted(df["product_category"].unique().tolist())

selected_city = st.sidebar.selectbox("City", cities)
selected_category = st.sidebar.selectbox("Product Category", categories)

filtered_df = df.copy()
if selected_city != "All":
    filtered_df = filtered_df[filtered_df["city"] == selected_city]
if selected_category != "All":
    filtered_df = filtered_df[filtered_df["product_category"] == selected_category]

# KPIs
c1, c2, c3 = st.columns(3)
c1.metric("Orders", len(filtered_df))
c2.metric("Total Revenue (INR)", f"₹{filtered_df['order_amount_inr'].sum():,.2f}")
c3.metric("Avg Order Value (INR)", f"₹{filtered_df['order_amount_inr'].mean():,.2f}")

# Chart & sample data
st.subheader("Revenue by City")
city_rev = filtered_df.groupby("city", as_index=False)["order_amount_inr"].sum()
st.bar_chart(city_rev.set_index("city"))

st.subheader("Filtered Orders Preview")
st.dataframe(filtered_df.head(20), use_container_width=True)

# Prediction section
st.subheader("Predict Order Amount (INR)")
col1, col2, col3 = st.columns(3)

with col1:
    month = st.selectbox("Month", list(range(1, 13)), index=10)
    day_of_week = st.selectbox("Day of Week (0=Mon, 6=Sun)", list(range(0, 7)), index=4)
    segment = st.selectbox("Customer Segment", sorted(df["customer_segment"].unique()))

with col2:
    city = st.selectbox("Order City", sorted(df["city"].unique()))
    channel = st.selectbox("Channel", sorted(df["channel"].unique()))
    category = st.selectbox("Category", sorted(df["product_category"].unique()))

with col3:
    quantity = st.number_input("Quantity", min_value=1, max_value=10, value=2)
    unit_price = st.number_input("Unit Price (INR)", min_value=500, max_value=20000, value=3499, step=100)
    discount = st.slider("Discount (%)", min_value=0, max_value=50, value=10, step=5)

if st.button("Predict Order Amount"):
    input_df = pd.DataFrame([{
        "month": month,
        "day_of_week": day_of_week,
        "customer_segment": segment,
        "city": city,
        "channel": channel,
        "product_category": category,
        "quantity": quantity,
        "unit_price_inr": unit_price,
        "discount_pct": discount,
    }])
    encoded = pd.get_dummies(input_df, drop_first=True).reindex(columns=feature_cols, fill_value=0)
    pred_val = model.predict(encoded)[0]
    st.success(f"Predicted Order Amount: ₹{pred_val:,.2f}")