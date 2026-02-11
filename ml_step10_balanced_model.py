"""
ML STEP 10: BALANCED PREDICTION MODEL

Problem:
The model was over-relying on previous day's total usage,
causing high predictions even when today's usage was low.

Solution:
Explicitly include today's total water usage as a feature
to balance historical and current consumption patterns.
"""

import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split

# ======================================================
# 1. LOAD DATA
# ======================================================
data = pd.read_csv("MLdata/water_data.csv")

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# ======================================================
# 2. FEATURE ENGINEERING
# ======================================================

# Day of week (captures weekend/weekday behavior)
data["DayOfWeek"] = data["Date"].dt.dayofweek

# Previous day's total usage (historical pattern)
data["Prev_Day_Total"] = data["Total_Liters"].shift(1)

# NEW FEATURE: Today's total usage (current behavior)
data["Today_Total"] = (
    data["Bathroom_Liters"]
    + data["Kitchen_Liters"]
    + data["Laundry_Liters"]
    + data["Gardening_Liters"]
)

# Target: Next day's total usage
data["Next_Day_Total"] = data["Total_Liters"].shift(-1)

# Remove rows with missing values
data = data.dropna()

# ======================================================
# 3. FEATURES & TARGET
# ======================================================
X = data[
    [
        "Bathroom_Liters",
        "Kitchen_Liters",
        "Laundry_Liters",
        "Gardening_Liters",
        "Today_Total",      # ⭐ NEW BALANCING FEATURE
        "Prev_Day_Total",
        "DayOfWeek",
    ]
]

y = data["Next_Day_Total"]

# ======================================================
# 4. TRAIN–TEST SPLIT (TIME-AWARE)
# ======================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# ======================================================
# 5. TRAIN BALANCED MODEL
# ======================================================
model = DecisionTreeRegressor(max_depth=2, random_state=42)
model.fit(X_train, y_train)

# ======================================================
# 6. EVALUATION
# ======================================================
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print("✅ Balanced model trained successfully")
print("Mean Absolute Error (MAE):", round(mae, 2))

# ======================================================
# 7. DEMO: EFFECT OF TODAY'S USAGE
# ======================================================
sample = X_test.iloc[-1]

print("\n🔍 Sample Analysis")
print("Yesterday's total usage:", sample["Prev_Day_Total"])
print("Today's total usage:", sample["Today_Total"])
print("Predicted next-day usage:", round(model.predict([sample])[0], 2))
