import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error

# Load dataset
data = pd.read_csv("MLdata/household_water_consumption.csv")

data["Date"] = pd.to_datetime(data["Date"])
data = data.sort_values("Date")

# Feature engineering
data["DayOfWeek"] = data["Date"].dt.dayofweek
data["Prev_Day_Total"] = data["Total_Liters"].shift(1)
data["Next_Day_Total"] = data["Total_Liters"].shift(-1)

data = data.dropna()

X = data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters",
    "Prev_Day_Total",
    "DayOfWeek"
]]

y = data["Next_Day_Total"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)



#Why you might use Decision Tree instead of Linear Regression:

#Linear Regression	                               Decision Tree
#Straight-line relationships	                   Non-linear patterns
#Simple	                                           More flexible
#May miss patterns	                               Can capture complex rules


# Train Decision Tree

#Linear Regression → straight ruler
#Decision Tree → question-based decision making.
# It asks questions and then make decisions.


#DecisionTreeRegressor:
#This is a Machine Learning algorithm
#Used when the output is numeric (regression)

#model:
#A variable name
#Used to store the ML model
#Think of it as:
#“A container that holds the trained brain.”

model = DecisionTreeRegressor(
    max_depth=5, random_state=42
)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluate
mae = mean_absolute_error(y_test, y_pred)

print("Decision Tree MAE:", round(mae, 2))
