from fastapi import FastAPI
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

model_path = "C:/Users/user/Desktop/my-project/backend/src/models/best_model.pkl"
model = joblib.load(model_path)

@app.get("/")
def home():
    return {"message": "Backend is running!"}

@app.post("/predict")
def predict(features: dict):
    X = pd.DataFrame([features])
    
    # NaN və inf dəyərləri təmizlə
    X = X.fillna(0)
    X = X.replace([float("inf"), float("-inf")], 0)
    
    y_pred = model.predict(X)
    
    # JSON-safe: NaN/inf yoxlayırıq və float olaraq qaytarırıq
    pred = y_pred[0]
    if np.isnan(pred) or np.isinf(pred):
        pred = 0.0
    return {"prediction": float(pred)}
