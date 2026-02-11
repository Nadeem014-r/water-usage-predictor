import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("MLdata/household_water_consumption.csv")


# Ensure proper date order
#Converts date text → real date object
# "24-01-05" becomes an actual date Python understands:
data["Date"] = pd.to_datetime(data["Date"])

#Sorts rows from oldest → newest
data = data.sort_values("Date")


# ----- Feature Engineering -----

# Day of week (0 = Monday, 6 = Sunday)
#.dt.dayofweek extracts the day number (0–6) from a date so it can be used in calculations or machine learning.

#Creates a NEW column called DayOfWeek
#Values are calculated from the Date column
data["DayOfWeek"] = data["Date"].dt.dayofweek


#Previous day's total usage
#Take yesterday’s total usage and place it in today’s row.”

#Creates a NEW column called Prev_Day_Total
#Values come from yesterday’s Total_Liters
data["Prev_Day_Total"] = data["Total_Liters"].shift(1)


# Target: next day's usage

#Creates a NEW column called Next_Day_Total
#Values come from tomorrow’s Total_Liters
data["Next_Day_Total"] = data["Total_Liters"].shift(-1)


# Remove rows with missing values due to shifting
data = data.dropna()

# Input features (enhanced)
X = data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters",
    "Prev_Day_Total",
    "DayOfWeek"
]]

# Target
y = data["Next_Day_Total"]


# Train-test split (no shuffle for time series)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    shuffle=False
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)

print("Improved model trained.")
print("Mean Absolute Error (MAE):", round(mae, 2))
