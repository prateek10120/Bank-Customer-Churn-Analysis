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
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

try:
    from model_utils import build_classification_metrics
except ImportError:
    from notebooks.model_utils import build_classification_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, CHART_DIR, MODEL_DIR = ROOT / "data", ROOT / "charts", ROOT / "models"
for directory in (DATA_DIR, CHART_DIR, MODEL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

CSV_PATH = DATA_DIR / "Churn_Modelling.csv"
DATA_URL = (
    "https://raw.githubusercontent.com/pdt0208/"
    "Banking-Churn-Modelling/main/Churn_Modelling.csv"
)
if not CSV_PATH.exists():
    pd.read_csv(DATA_URL).to_csv(CSV_PATH, index=False)

df = pd.read_csv(CSV_PATH)
if "Exited" not in df.columns:
    raise ValueError("Expected target column 'Exited' in the dataset.")
if df.empty:
    raise ValueError("The churn dataset contains no rows.")
if df["Exited"].isna().any() or not set(df["Exited"].unique()).issubset({0, 1}):
    raise ValueError("Target column 'Exited' must contain only non-null 0/1 labels.")

X = df.drop(columns=["Exited", "RowNumber", "CustomerId", "Surname"], errors="ignore")
y = df["Exited"].astype(int)
if X.empty:
    raise ValueError("No feature columns remain after removing identifiers and target.")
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
        ("classifier", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=42, n_jobs=-1
        )),
    ]
)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
probabilities = pipeline.predict_proba(X_test)[:, 1]
metrics = build_classification_metrics(
    y_test.tolist(), predictions.tolist(), probabilities.tolist(), len(df), len(X_train)
)
metrics_path = DATA_DIR / "model_metrics.json"
metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
joblib.dump(pipeline, MODEL_DIR / "churn_random_forest.joblib")

fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, predictions, ax=ax, colorbar=False)
fig.tight_layout()
fig.savefig(CHART_DIR / "model_confusion_matrix.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, probabilities, ax=ax)
fig.tight_layout()
fig.savefig(CHART_DIR / "model_roc_curve.png", dpi=150)
plt.close(fig)
print(f"Saved held-out metrics to {metrics_path}")
print(f"ROC-AUC: {metrics['roc_auc']:.3f}")
