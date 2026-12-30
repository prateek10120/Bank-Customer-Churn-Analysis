# Churn model evaluation

## Reproduce
From the repository root, install dependencies and run:

```bash
pip install -r requirements.txt
python notebooks/model.py
```

The script downloads the public dataset if needed, performs a stratified 80/20 train/test split, trains a class-weighted Random Forest pipeline, and saves:
- `data/model_metrics.json` — held-out classification metrics
- `models/churn_pipeline.joblib` — fitted preprocessing and model pipeline
- `charts/model_confusion_matrix.png` — confusion matrix
- `charts/model_roc_curve.png` — ROC curve

## Evaluation notes
- The target is `Exited`; the positive class represents customers who left.
- RowNumber, CustomerId and Surname are excluded as identifier-like fields.
- The test split is held out from model fitting.
- ROC-AUC and class-wise precision, recall and F1 are reported after execution.
- Results are dependent on the dataset version and package versions. Use the generated metrics file rather than copying unverified figures into a report.

## Limitations
This is a baseline educational model. It has not been calibrated, externally validated, monitored for drift, or assessed for fairness and business impact. It should not be used to make real customer decisions without further review.
