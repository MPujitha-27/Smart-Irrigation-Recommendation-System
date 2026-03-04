import numpy as np
import pandas as pd

np.random.seed(42)
n = 2000

crop_types = ["Rice", "Wheat", "Maize", "Vegetables"]
soil_types = ["Sandy", "Clay", "Loamy"]

df = pd.DataFrame({
    "soil_moisture": np.random.uniform(5, 60, n),
    "temperature": np.random.uniform(15, 45, n),
    "humidity": np.random.uniform(20, 90, n),
    "rainfall": np.random.uniform(0, 50, n),
    "days_since_last_irrigation": np.random.randint(1, 10, n),
    "crop_type": np.random.choice(crop_types, n),
    "soil_type": np.random.choice(soil_types, n)
})

# Irrigation Decision Logic
df["Irrigation_Needed"] = (
    (df["soil_moisture"] < 30) &
    (df["rainfall"] < 15) &
    (df["days_since_last_irrigation"] > 3)
).astype(int)

# Irrigation Type
def irrigation_type(row):
    if row["soil_moisture"] < 20:
        return "Drip"
    elif row["soil_moisture"] < 35:
        return "Sprinkler"
    else:
        return "Flood"

df["Irrigation_Type"] = df.apply(irrigation_type, axis=1)

df["Water_Amount"] = (50 - df["soil_moisture"]) * 4
df["Duration"] = df["Water_Amount"] / 8

df.to_csv("irrigation_data.csv", index=False)
print("Dataset created successfully.")