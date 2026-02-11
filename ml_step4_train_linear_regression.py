import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

#LinearRegression:
#imports the Linear Regression model
#To train a model that learns a linear relationship between X and y
#Used when output is numeric


#mean_absolute_error:
#To check how wrong the model’s predictions are
#Calculates average absolute difference between:
#predicted value
#actual value

#Load dataset:
data=pd.read_csv("MLdata/household_water_consumption.csv")

# Features (X) and target (y):

X=data[[
    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters"
]]
y=data["Total_Liters"]

# Train-test split:
X_train, X_test, y_train, y_test =train_test_split(
    X,y,
    test_size=0.2,
    random_state=42
)


#Create and train the model(meaning of below 2 lines):

#Create a new Linear Regression model.
#“Bring an empty brain that is ready to learn.”:
model = LinearRegression()


#Teach the model using training data:
#Model looks at X_train (inputs)
#Compares with y_train (correct answers)
#Learns a rule to connect inputs → output:
model.fit(X_train, y_train)


#Use the trained model to predict output values for the test input data:
#Model has never seen this data before.
#Model makes its best guess for the output.
## Make predictions on test data:
y_pred = model.predict(X_test)


#Calculate the average error between the actual values and the predicted values:
## Evaluate model:
mae = mean_absolute_error(y_test, y_pred)

#“Lower MAE means better prediction accuracy.”:
print("Model trained successfully.")
print("Mean Absolute Error (MAE):", round(mae, 2))


# print(y_test.values[:5])
# print(y_pred[:5])

#Here problem is mae=0.0; no learning so we have t change it.












