import joblib
import pandas as pd
import numpy as np

# Load trained models
emission_model = joblib.load("emission_model.pkl")
score_model = joblib.load("score_model.pkl")

def predict_pipeline(energy, water, waste, renewable, production):
    
    # --------------------------
    # 1️⃣ Predict Carbon
    # --------------------------
    input_df = pd.DataFrame([{
        "energy": energy,
        "water": water,
        "waste": waste,
        "renewable": renewable,
        "production": production
    }])
    
    carbon_prediction = emission_model.predict(input_df)[0]
    
    # --------------------------
    # 2️⃣ Predict Sustainability Score
    # --------------------------
    score_input = input_df.copy()
    score_input["carbon"] = carbon_prediction
    
    score_prediction = score_model.predict(score_input)[0]
    
    # --------------------------
    # 3️⃣ Simulate Improvements
    # --------------------------
    
    improvements = {
        "Increase Renewable Energy": {
            "energy": energy,
            "water": water,
            "waste": waste,
            "renewable": renewable * 1.15,
            "production": production
        },
        "Improve Energy Efficiency": {
            "energy": energy * 0.85,
            "water": water,
            "waste": waste,
            "renewable": renewable,
            "production": production
        },
        "Reduce Water Usage": {
            "energy": energy,
            "water": water * 0.80,
            "waste": waste,
            "renewable": renewable,
            "production": production
        },
        "Reduce Waste": {
            "energy": energy,
            "water": water,
            "waste": waste * 0.80,
            "renewable": renewable,
            "production": production
        }
    }
    
    best_action = None
    best_score = score_prediction
    best_carbon = carbon_prediction
    
    for action, values in improvements.items():
        
        temp_df = pd.DataFrame([values])
        
        new_carbon = emission_model.predict(temp_df)[0]
        
        temp_df["carbon"] = new_carbon
        
        new_score = score_model.predict(temp_df)[0]
        
        if new_score > best_score:
            best_score = new_score
            best_action = action
            best_carbon = new_carbon
    
    # --------------------------
    # 4️⃣ Return Results
    # --------------------------
    
    return {
        "current_carbon": round(carbon_prediction, 2),
        "current_score": round(score_prediction, 2),
        "recommended_action": best_action,
        "improved_carbon": round(best_carbon, 2),
        "improved_score": round(best_score, 2),
        "score_gain": round(best_score - score_prediction, 2)
    }


# Example Test Run
if __name__ == "__main__":
    
    result = predict_pipeline(
        energy=4000000,
        water=150000,
        waste=5000,
        renewable=20,
        production=50000
    )
    
    print("\nAI Decision Output:")
    for k, v in result.items():
        print(f"{k}: {v}")
