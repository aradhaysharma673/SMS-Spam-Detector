from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import uvicorn

app = FastAPI(title="SMS Spam Detector", version="1.0")
model = joblib.load("model.joblib")

class Message(BaseModel):
    text: str

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(msg: Message):
    pred = model.predict([msg.text])[0]
    proba = getattr(model, \"predict_proba\", None)
    score = float(proba([msg.text])[0][1]) if proba else None
    return {
        "label": "spam" if pred==1 else "ham",
        "spam_score": round(score, 4) if score is not None else None
    }

if __name__ == \"__main__\":
    uvicorn.run(app, host=\"0.0.0.0\", port=8000)
