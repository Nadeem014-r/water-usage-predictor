import pandas as pd

# Load dataset
data=pd.read_csv("MLdata/household_water_consumption.csv")

# Select input features (X)
#“Input features represent activity-level water usage.”
#Selecting features = choosing what inputs you will give to the ML model.

#Using [[ ]] means you are creating a 2-D matrix (table).
X=data[[

    "Bathroom_Liters",
    "Kitchen_Liters",
    "Laundry_Liters",
    "Gardening_Liters"
]]

#Select target variable (y)
#“Target variable is total household water consumption.”
#This is what the model should learn to predict.
y=data["Total_Liters"]

print("Input features (X) preview:") # checking is there any error.
print(X.head())  #shows the first 5 rows by default.

print("Target variable (y) preview:")
print(y.head())  #Shows first 5 values of the target column.

print("Shapee of X: ",X.shape)  #(rows, columns)

##e.g:Shape of X: (100, 4) that means:
#100 rows → 100 data samples (days / houses / records)
#4 columns → 4 input features

print("Shape of y: ",y.shape)
# e.g: y.shape → (rows,)
#Example: (100,) which menas: One output value per row.