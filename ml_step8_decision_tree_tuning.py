import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("MLdata/household_water_consumption.csv")

# Prepare date
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# Feature engineering (same as before)
data["DayOfWeek"] = data["Date"].dt.dayofweek
data["Prev_Day_Total"] = data["Total_Liters"].shift(1)
data["Next_Day_Total"] = data["Total_Liters"].shift(-1)

data = data.dropna()

# Features and target
X = data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters",
    "Prev_Day_Total",
    "DayOfWeek"
]]
y = data["Next_Day_Total"]

# Time-aware split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Try a few depths (very light tuning)
#“The optimal tree depth balances bias and variance.”:
for depth in [2, 3, 5, 7]:
    model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"Decision Tree (max_depth={depth}) MAE:", round(mae, 2))


    # fromoutput:
    #Best model = Decision Tree with max_depth=2
    #As depth increases, MAE gets worse
