# Reproducibility guide

1. Install the declared Python dependencies.
2. Keep the source CSV in `data/Churn_Modelling.csv` or allow the training script to download it.
3. Run `python notebooks/model.py` from the repository root.
4. Run `pytest -q` and `python -m compileall -q notebooks tests`.
5. Preserve the random seed when comparing model revisions.

The training script writes generated metrics, model artifacts and charts locally. Regenerate outputs from the current source data before quoting them in a report.
