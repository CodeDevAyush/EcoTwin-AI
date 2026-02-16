import numpy as np
import pandas as pd

np.random.seed(42)

n_samples = 5000

energy = np.random.uniform(1_000_000, 8_000_000, n_samples)
water = np.random.uniform(50_000, 300_000, n_samples)
waste = np.random.uniform(1_000, 10_000, n_samples)
renewable = np.random.uniform(0, 100, n_samples)
production = np.random.uniform(10_000, 100_000, n_samples)

# Create carbon emission formula (realistic relationship)
carbon = (
    0.0005 * energy +
    0.02 * water +
    0.5 * waste +
    0.3 * production -
    15 * renewable +
    np.random.normal(0, 500, n_samples)
)

data = pd.DataFrame({
    "energy": energy,
    "water": water,
    "waste": waste,
    "renewable": renewable,
    "production": production,
    "carbon": carbon
})

print(data.head())

from sklearn.model_selection import train_test_split

X = data[["energy", "water", "waste", "renewable", "production"]]
y = data["carbon"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

from sklearn.ensemble import RandomForestRegressor

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

from sklearn.metrics import mean_absolute_error, r2_score

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print(f"MAE: {mae}")
print(f"R2 Score: {r2}")

import matplotlib.pyplot as plt

importances = model.feature_importances_
feature_names = X.columns

plt.bar(feature_names, importances)
plt.title("Feature Importance")
plt.xticks(rotation=45)
plt.show()

import joblib

joblib.dump(model, "emission_model.pkl")
print("Model saved successfully!")
