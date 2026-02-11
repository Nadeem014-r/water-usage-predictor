import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


#“Teaching the computer to predict tomorrow’s water usage using today’s data.”

data=pd.read_csv("MLdata/household_water_consumption.csv")

# Sort by date (VERY IMPORTANT for time-based prediction):
#This line converts the Date column from text (string) into real date format that Python understands.
#Converts date text → real date format
#Why?
#Computers must understand dates as dates, not text:
data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")


#This line creates a new column that contains the next day’s total water usage by shifting the existing column upward.
data["Next_Day_Total_Liters"] = data["Total_Liters"].shift(-1)


#Drop last row (it has no next day)
data = data.dropna()


# Input features (today's usage)
X = data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters"
]]


# Target = tomorrow's total usage
y = data["Next_Day_Total_Liters"]


# Train-test split (NO SHUFFLING for time series)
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

print("Next-day prediction model trained.")
print("Mean Absolute Error (MAE):", round(mae, 2))



