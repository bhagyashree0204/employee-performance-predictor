from fastapi import FastAPI
import pandas as pd
from src.predict import predict

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Employee Performance API"}

@app.post("/predict")
def predict_performance(data: dict):
    df = pd.DataFrame([data])
    prediction = predict(df)
    return {"prediction": str(prediction[0])}