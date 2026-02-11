import pandas as pd

from sklearn.model_selection import train_test_split
#sklearn
#Short for scikit-learn
#A popular machine learning library in Python
# model_selection is a part (module) of sklearn that helps you choose, split, 
# and evaluate machine learning models.
#train_test_split is a function that divides your data into training data and testing data.
#train_test_split randomly chooses data for training and testing.


#Load dataset:
data=pd.read_csv("MLdata/household_water_consumption.csv")


#select input features(X):
X=data[[

    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters"
]]

# select target variable(y):
y=data["Total_Liters"] 

#Split data into training & testing:

#Train–test split ensures:
#honest evaluation
#real learning
#professional ML practice


# Split data into training and testing sets
# 80% data for training the model, 20% for testing (same split every time)
# X_train, y_train → used to teach/train the model; X_test, y_test → used to test it
# Randomly split data into 80% train and 20% test
#random_state makes random shuffling happen in the same way every time.

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42  
)





#One-line summary ✍️
#These lines of code prints how many rows and columns are present in training and testing datasets:

print("Training data shape:")


print("X_train:", X_train.shape)
#Prints:
#How many rows (samples) are in training input
#How many columns (features) are used for training.


print("y_train:", y_train.shape)
#Prints:
#How many output values are in training data.


print("\nTesting data shape:")


print("X_test:", X_test.shape)
#Prints:
#How many rows are in testing input
#How many features(columns)


#Prints:
#How many correct outputs exist for test data

print("y_test:", y_test.shape)
