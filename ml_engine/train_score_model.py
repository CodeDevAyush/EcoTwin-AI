import numpy as np
import pandas as pd

np.random.seed(42)

n_samples = 5000

energy = np.random.uniform(1_000_000, 8_000_000, n_samples)
water = np.random.uniform(50_000, 300_000, n_samples)
waste = np.random.uniform(1_000, 10_000, n_samples)
renewable = np.random.uniform(0, 100, n_samples)
production = np.random.uniform(10_000, 100_000, n_samples)

# Recreate carbon formula (same as Model 1)
carbon = (
    0.0005 * energy +
    0.02 * water +
    0.5 * waste +
    0.3 * production -
    15 * renewable +
    np.random.normal(0, 500, n_samples)
)

# Normalize values between 0 and 1 for scoring logic
carbon_norm = (carbon - carbon.min()) / (carbon.max() - carbon.min())
energy_norm = (energy - energy.min()) / (energy.max() - energy.min())
water_norm = (water - water.min()) / (water.max() - water.min())
waste_norm = (waste - waste.min()) / (waste.max() - waste.min())
renewable_norm = (renewable - renewable.min()) / (renewable.max() - renewable.min())

# Sustainability score formula (with noise)
score = (
    100
    - 35 * carbon_norm
    - 25 * energy_norm
    - 20 * water_norm
    - 10 * waste_norm
    + 10 * renewable_norm
    + np.random.normal(0, 2, n_samples)
)

data = pd.DataFrame({
    "energy": energy,
    "water": water,
    "waste": waste,
    "renewable": renewable,
    "production": production,
    "carbon": carbon,
    "score": score
})

print(data.head())


from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

X = data[["energy", "water", "waste", "renewable", "production", "carbon"]]
y = data["score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"MAE: {mae}")
print(f"R2 Score: {r2}")


import matplotlib.pyplot as plt

importances = model.feature_importances_
feature_names = X.columns

plt.figure()
plt.bar(feature_names, importances)
plt.xticks(rotation=45)
plt.title("Feature Importance for Sustainability Score")
plt.show()


import joblib

joblib.dump(model, "score_model.pkl")
print("Score model saved successfully!")
