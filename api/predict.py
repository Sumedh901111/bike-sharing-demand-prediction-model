from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("model.pkl")
pipeline = joblib.load("pipeline.pkl")

class InputFeatures(BaseModel):
    temp: float
    atemp: float
    hum: float
    windspeed: float
    hour: int
    weekday: int
    month: int
    year: int
    cnt_lag1: float
    cnt_roll3: float
    season: int
    holiday: int
    workingday: int
    weathersit: int

@app.post("/predict")
def predict(features: InputFeatures):
    input_df = pd.DataFrame([features.dict()])
    processed = pipeline.transform(input_df)
    prediction = model.predict(processed)
    return {"predicted_cnt": int(prediction[0])}
