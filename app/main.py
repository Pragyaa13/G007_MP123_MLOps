import json
import joblib
import pandas as pd
import yaml

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field


# Load configuration
with open("params.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


# Initialize FastAPI
app = FastAPI(
    title="MP123 Helpline Call Length Prediction",
    version="1.0"
)


# Load trained model
model_path = Path(config["output"]["model_path"])

model = joblib.load(model_path)

# Define prediction input schema
class PredictionRequest(BaseModel):
    queue_wait_sec: float = Field(..., ge=0)
    agent_exp_months: float = Field(..., le=100)
    previous_calls: int
    issue_count: int
    hour: int
    caller_age: int
    language: str
    team: str

@app.get("/health")
def health():
    return {"status": "ok"}
@app.post("/predict")
def predict(request: PredictionRequest):

    input_data = pd.DataFrame(
        [request.model_dump()]
    )

    prediction = float(
        model.predict(input_data)[0]
    )
    print(
        json.dumps({
            "event": "prediction",
            "prediction": prediction,
            "model": "mp123-model"
        }),
        flush=True
    )

    return {"prediction": prediction}