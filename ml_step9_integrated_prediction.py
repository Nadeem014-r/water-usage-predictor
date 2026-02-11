import pandas as pd
from sklearn.tree import DecisionTreeRegressor

# ----------------------------
# 1. LOAD DATA
# ----------------------------
data = pd.read_csv("MLdata/household_water_consumption.csv")

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# ----------------------------
# 2. FEATURE ENGINEERING
# ----------------------------
data["DayOfWeek"] = data["Date"].dt.dayofweek
data["Prev_Day_Total"] = data["Total_Liters"].shift(1)
data["Next_Day_Total"] = data["Total_Liters"].shift(-1)

data = data.dropna()

# ----------------------------
# 3. FEATURES & TARGET
# ----------------------------
X = data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters",
    "Prev_Day_Total",
    "DayOfWeek"
]]

y = data["Next_Day_Total"]

# ----------------------------
# 4. TRAIN FINAL ML MODEL
# ----------------------------
model = DecisionTreeRegressor(max_depth=2, random_state=42)
model.fit(X, y)

# ----------------------------
# 5. PREDICT TOMORROW'S USAGE
# ----------------------------
latest_day = data.iloc[-1]

latest_features = [[
    latest_day["Bathroom_Liters"],
    latest_day["Kitchen_Liters"],
    latest_day["Laundry_Liters"],
    latest_day["Gardening_Liters"],
    latest_day["Prev_Day_Total"],
    latest_day["DayOfWeek"]
]]

#model.predict() always returns an array, and [0] is used to extract the single predicted value from that array.
predicted_tomorrow = model.predict(latest_features)[0]

print("\n🔮 Predicted water usage for tomorrow:",
      round(predicted_tomorrow, 2), "liters")

# ----------------------------
# 6. WATER TANK LOGIC
# ----------------------------
tank_capacity = 1000  # liters

days_left = tank_capacity / predicted_tomorrow
hours_left = days_left * 24

print("Estimated days water will last:", round(days_left, 2))
print("Estimated time left:", round(hours_left, 1), "hours")

# ----------------------------
# 7. ACTIVITY ESTIMATION
# ----------------------------
remaining_water = tank_capacity - predicted_tomorrow

water_per_shower = 40
water_per_laundry = 80
water_per_cooking = 10

showers_left = remaining_water // water_per_shower
laundry_left = remaining_water // water_per_laundry
cooking_left = remaining_water // water_per_cooking

print("\nWith remaining water you can do approximately:")
print("- Take", int(showers_left), "showers")
print("- Do", int(laundry_left), "laundry cycles")
print("- Do", int(cooking_left), "cookings")

# ----------------------------
# 8. WARNINGS & SUGGESTIONS
# ----------------------------
if days_left <= 1:
    print("\n⚠️ Warning: Water may finish within a day!")
    print("Suggestion: Refill tank and avoid laundry & showers.")
elif days_left <= 2:
    print("\n⚠️ Alert: Reduce water usage.")
    print("Suggestion: Avoid laundry today.")
else:
    print("\n✅ Water level is sufficient for now.")

# ----------------------------
# 9. CONFIDENCE (ML-BASED)
# ----------------------------
data_points = len(data)

if data_points < 30:
    confidence = "Low"
elif data_points < 90:
    confidence = "Medium"
else:
    confidence = "High"

print("Prediction confidence:", confidence)
