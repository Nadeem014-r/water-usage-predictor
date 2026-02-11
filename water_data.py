import json
new_day={
    "day": "Wednesday", 
    "people": 3, 
    "baths": 3, 
    "laundry": 1, 
    "cooking": 3, 
    "total_usage":240, 
}
# Read existing data (LIST)......
with open("water_usage.json", "r") as file:
    all_days = json.load(file)

# Append new day.....
all_days.append(new_day)

# Write back updated list
with open("water_usage.json", "w") as file:
    json.dump(all_days, file)

print("Day data added successfully")
print(all_days)
