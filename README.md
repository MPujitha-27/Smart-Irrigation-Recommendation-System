# Smart Irrigation Prediction System

This project predicts whether irrigation is needed based on:

- Soil Moisture
- Temperature
- Humidity
- Rainfall

Models used:
- Logistic Regression
- Random Forest
- XGBoost

The best performing model is automatically selected and saved.

To run:

1. python generate_dataset.py
2. python train.py
3. streamlit run app.py