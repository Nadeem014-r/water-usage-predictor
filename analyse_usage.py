import json
tank_capacity=1000;
# Read past water usage data from JSON file
with open("water_usage.json",'r') as file:
    all_days=json.load(file)

# print("Daily water usage history:")
# for day in all_days:
#     print(day)

# Calculate total water usage
total=0

for day in all_days:
    total= total+day['total_usage']

# Calculate average daily usage
average_usage= total/len(all_days)

##My system uses past daily water usage to calculate average consumption.
## This forms the base for future prediction.”


print("Average daily water usage: ",average_usage,"liters")
days_left=tank_capacity/average_usage


## If you predict using 2 days of data → prediction may be wrong
##If you predict using 20 days of data → prediction is more reliable.
##Confidence tells the user how reliable the prediction is.
### Show prediction confidence:

days_data=len(all_days)

if days_data<3:
   confidence= "Low"
elif days_data<7:
    confidence="Medium"
else:
    confidence="High"

print("Estimated days water will last:",round(days_left,2))

##“The system converts predicted days into hours to give a clearer estimate of when water shortage may occur.”

hours_left=days_left*24
print("Estimated time left :",round(hours_left,1),"hours")

### Convert remaining water into activities:
remaining_water=tank_capacity-average_usage

water_per_shower=40
water_per_laundry=80
water_per_cooking=10

shower_left=remaining_water//water_per_shower
laundry_left=remaining_water//water_per_laundry
cooking_left=remaining_water//water_per_cooking
## // means whole number only (you can’t take half a shower).

print("With remaining water u can do approximately:")
print("-Take ",int(shower_left),"showers")
print("-Do ",int(laundry_left),"laundary cycles")
print("-Do ",int(cooking_left),"cookings")

### Generate warnings and suggestions:

if days_left<=1:
    print("⚠️ Warning: Water may finish within a day!.If possible please refill the tank")
    print("Suggestion: Avoid showers and laundary for today to save water")
    
elif days_left<=2:
    print("⚠️ Alert: Please reduce water usage.")
    print("Suggestion: Avoid laundry today to save water")
else:
    print("✅ Water level is sufficient for now.")

print("Prediction confidence:", confidence)


