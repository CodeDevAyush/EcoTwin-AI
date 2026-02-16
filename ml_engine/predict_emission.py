import joblib
import pandas as pd

model = joblib.load("emission_model.pkl")

# Example new factory input
new_data = pd.DataFrame([{
    "energy": 4000000,
    "water": 150000,
    "waste": 5000,
    "renewable": 20,
    "production": 50000
}])

prediction = model.predict(new_data)

print(f"Predicted Carbon Emission: {prediction[0]}")
