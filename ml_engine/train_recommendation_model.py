import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import joblib

np.random.seed(42)

n_samples = 4000

energy = np.random.uniform(1_000_000, 8_000_000, n_samples)
water = np.random.uniform(50_000, 300_000, n_samples)
waste = np.random.uniform(1_000, 10_000, n_samples)
renewable = np.random.uniform(0, 100, n_samples)
production = np.random.uniform(10_000, 100_000, n_samples)

carbon = (
    0.0005 * energy +
    0.02 * water +
    0.5 * waste +
    0.3 * production -
    15 * renewable +
    np.random.normal(0, 500, n_samples)
)

# Normalize values
def normalize(arr):
    return (arr - arr.min()) / (arr.max() - arr.min())

def calculate_score(energy, water, waste, renewable, carbon):
    carbon_n = normalize(carbon)
    energy_n = normalize(energy)
    water_n = normalize(water)
    waste_n = normalize(waste)
    renewable_n = normalize(renewable)
    
    score = (
        100
        - 35 * carbon_n
        - 25 * energy_n
        - 20 * water_n
        - 10 * waste_n
        + 10 * renewable_n
    )
    return score

baseline_score = calculate_score(energy, water, waste, renewable, carbon)

# Simulate improvements
score_renewable = calculate_score(energy, water, waste, renewable * 1.15, carbon * 0.9)
score_energy = calculate_score(energy * 0.8, water, waste, renewable, carbon * 0.92)
score_water = calculate_score(energy, water * 0.75, waste, renewable, carbon * 0.95)
score_waste = calculate_score(energy, water, waste * 0.75, renewable, carbon * 0.93)

# Stack improvements
improvements = np.vstack([
    score_renewable - baseline_score,
    score_energy - baseline_score,
    score_water - baseline_score,
    score_waste - baseline_score
])

# Best action = argmax improvement
labels = np.argmax(improvements, axis=0)

data = pd.DataFrame({
    "energy": energy,
    "water": water,
    "waste": waste,
    "renewable": renewable,
    "production": production,
    "carbon": carbon,
    "action": labels
})

print(data.head())

X = data[["energy", "water", "waste", "renewable", "production", "carbon"]]
y = data["action"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)


model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy}")
print(classification_report(y_test, predictions))

joblib.dump(model, "recommendation_model.pkl")
print("Recommendation model saved successfully!")
