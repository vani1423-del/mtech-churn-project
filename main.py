from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

# 1. Load the saved pipeline
pipeline = joblib.load('churn_model_pipeline.pkl')

app = FastAPI(title="Telco Churn Prediction API")

# 2. Define the input format (matches CSV columns)
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def home():
    return {"message": "Telco Churn API is running. Visit /docs for the UI."}

@app.post("/predict")
def predict(customer: CustomerData):
    # Convert input data to DataFrame for the pipeline
    input_df = pd.DataFrame([customer.dict()])

    # Get prediction and probability
    prediction = pipeline.predict(input_df)[0]
    probability = pipeline.predict_proba(input_df)[0][1]

    return {
        "churn_prediction": "Yes" if prediction == 1 else "No",
        "probability": f"{probability:.2f}"
    }
