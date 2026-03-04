import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

df = pd.read_csv("irrigation_data.csv")

features = [
    "soil_moisture","temperature","humidity","rainfall",
    "days_since_last_irrigation","crop_type","soil_type"
]

X = df[features]

os.makedirs("models", exist_ok=True)

categorical = ["crop_type","soil_type"]
numerical = [
    "soil_moisture","temperature","humidity",
    "rainfall","days_since_last_irrigation"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("num","passthrough",numerical),
        ("cat",OneHotEncoder(),categorical)
    ]
)

# Pipeline for Irrigation Needed
pipeline_need = Pipeline([
    ("preprocessor",preprocessor),
    ("model",RandomForestClassifier())
])

y1 = df["Irrigation_Needed"]
X_train,X_test,y_train,y_test = train_test_split(X,y1,test_size=0.2,random_state=42)

pipeline_need.fit(X_train,y_train)

print(classification_report(y_test,pipeline_need.predict(X_test)))

joblib.dump(pipeline_need,"models/irrigation_needed.pkl")

# Pipeline for Irrigation Type
pipeline_type = Pipeline([
    ("preprocessor",preprocessor),
    ("model",RandomForestClassifier())
])

pipeline_type.fit(X,df["Irrigation_Type"])
joblib.dump(pipeline_type,"models/irrigation_type.pkl")

# Regression pipelines
pipeline_water = Pipeline([
    ("preprocessor",preprocessor),
    ("model",RandomForestRegressor())
])

pipeline_water.fit(X,df["Water_Amount"])
joblib.dump(pipeline_water,"models/water_amount.pkl")

pipeline_duration = Pipeline([
    ("preprocessor",preprocessor),
    ("model",RandomForestRegressor())
])

pipeline_duration.fit(X,df["Duration"])
joblib.dump(pipeline_duration,"models/duration.pkl")

print("Models trained successfully.")