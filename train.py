import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os

# 1) Load dataset (uses the classic SMS Spam Collection format: label,text)
# If you don’t have a file yet, it will download a small sample automatically.
DATA_PATH = "sms_spam.csv"

if not os.path.exists(DATA_PATH):
    sample = pd.DataFrame({
        "label": ["ham","spam","ham","spam","ham","spam"],
        "text": [
            "Are we still on for 6pm?",
            "Limited offer! Claim your free prize now",
            "I'll call you after class",
            "WIN cash now. Click the link",
            "Project meeting moved to 11",
            "Congratulations! You have been selected"
        ]
    })
    sample.to_csv(DATA_PATH, index=False)

df = pd.read_csv(DATA_PATH)
df = df.dropna(subset=["text","label"])
df["label"] = df["label"].map({"ham":0,"spam":1}).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 2) Build pipeline: TF‑IDF (uni+bi) + Logistic Regression with class weights
# Estimate class weights from training labels
classes = [0,1]
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
class_weight = {cls:w for cls,w in zip(classes, weights)}

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1,2), min_df=2)),
    ("clf", LogisticRegression(max_iter=200, class_weight=class_weight))
])

pipe.fit(X_train, y_train)

# 3) Evaluate
y_pred = pipe.predict(X_test)
print(classification_report(y_test, y_pred, digits=3))

# 4) Persist
joblib.dump(pipe, "model.joblib")
print(\"Saved model.joblib\")
