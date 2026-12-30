"""Train and evaluate a reproducible customer-churn baseline model.

Run from the repository root:
    pip install -r requirements.txt
    python notebooks/model.py

The script downloads the public CSV into data/ when it is missing.
It reports held-out metrics; it does not claim that the model is production-ready.
"""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder\ntry:\n    from model_utils import build_classification_metrics  # Direct script execution\nexcept ImportError:\n    from notebooks.model_utils import build_classification_metrics  # Test/package execution

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHART_DIR = ROOT / "charts"
MODEL_DIR = ROOT / "models"
for directory in (DATA_DIR, CHART_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "Churn_Modelling.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/pdt0208/"
    "Banking-Churn-Modelling/main/Churn_Modelling.csv"
)

if not CSV_PATH.exists():
    data = pd.read_csv(DATA_URL)
    data.to_csv(CSV_PATH, index=False)

df = pd.read_csv(CSV_PATH)
if "Exited" not in df.columns:
    raise ValueError("Expected target column 'Exited' in the dataset.")

# Identifier-like columns are excluded to avoid learning arbitrary IDs/names.
X = df.drop(columns=["Exited", "RowNumber", "CustomerId", "Surname"], errors="ignore")
y = df["Exited"].astype(int)

categorical = X.select_dtypes(include=["object", "category"]).columns.tolist()
numeric = [column for column in X.columns if column not in categorical]

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numeric", "passthrough", numeric),
    ],
    remainder="drop",
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1,
            ),
        ),
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]

metrics = build_classification_metrics(\n    y_test, predictions, probabilities, len(df), len(X_train)\n)
