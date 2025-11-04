# SMS Spam Detector (Python + FastAPI)

A tiny, production‑style baseline for classifying SMS messages as spam or ham.

## Setup
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt

## Train
python app/train.py
# This creates app/model.joblib

## Serve
python app/serve.py
# Visit http://localhost:8000/docs to try the POST /predict endpoint

## Example request
POST /predict
{
  "text": "Limited offer! Claim your free prize now"
}

## Notes
- TF‑IDF (uni+bi), Logistic Regression, class‑weight balancing.
- Replace sms_spam.csv with a larger dataset for real results.
- Safe baseline for learning and showcasing on GitHub.

