from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split

base_dir = Path(__file__).resolve().parent
df = pd.read_csv(base_dir / "solemate_sales_dummy_500.csv")

print("Rows, Columns:", df.shape)
print("Total Revenue (INR):", round(df["order_amount_inr"].sum(), 2))

df["order_date"] = pd.to_datetime(df["order_date"])
df["month"] = df["order_date"].dt.month
df["day_of_week"] = df["order_date"].dt.dayofweek

features = [
    "month",
    "day_of_week",
    "customer_segment",
    "city",
    "channel",
    "product_category",
    "quantity",
    "unit_price_inr",
    "discount_pct",
]
target = "order_amount_inr"

X = pd.get_dummies(df[features], drop_first=True)
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = root_mean_squared_error(y_test, preds)

print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

joblib.dump(
    {"model": model, "columns": X.columns.tolist()},
    base_dir / "model.joblib",
)
print("Saved model.joblib successfully.")