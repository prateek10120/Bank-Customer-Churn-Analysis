# Bank Customer Churn Analysis

**Student:** Prateek Singh Rajput  
**Programme:** B.Tech CSE-AIML  
**Project:** Exploratory analysis of customer churn in a public banking dataset

## Objective
Explore customer attributes associated with account churn and prepare reproducible summaries that can support customer-retention decisions.

## Dataset
The project uses the public Bank Customer Churn Modelling dataset (10,000 records). The target column is `Exited` (1 = churned, 0 = retained).

Source dataset: [Banking Churn Modelling](https://github.com/pdt0208/Banking-Churn-Modelling)

The analysis script downloads the CSV into `data/` when it is not already present. Review the dataset source and terms before reuse.

## Run the Python analysis
Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python notebooks/analysis.py
```

The script performs basic data-quality checks, creates segment summaries and saves charts and recalculated CSV files under `charts/` and `data/`.

## Train the baseline model

Run `python notebooks/model.py` to train a reproducible Random Forest baseline. The script writes held-out metrics to `data/model_metrics.json`, a serialized pipeline to `models/`, and evaluation plots to `charts/`. Review the metrics and model limitations before drawing conclusions.

## Automated checks

Run `pytest -q` and `python -m compileall -q notebooks tests` locally. GitHub Actions runs these checks on pushes and pull requests.

## Oracle SQL
Open `sql/oracle_analysis.sql`, create the table in Oracle SQL Developer, import the source CSV with matching columns, and run the queries.

## Repository structure
- `notebooks/analysis.py` — reproducible exploratory analysis
- `notebooks/model.py` — train and evaluate the churn classification baseline
- `notebooks/model_utils.py` — reusable, validated evaluation metrics
- `notebooks/data_validation.py` — dataset schema and target checks
- `notebooks/threshold_analysis.py` — threshold comparison utility
- `tests/test_threshold_analysis.py` — threshold helper tests
- `tests/` — unit tests for evaluation helpers
- `.github/workflows/python-checks.yml` — automated quality checks
- `sql/oracle_analysis.sql` — Oracle SQL table and analysis queries
- `charts/` — generated visualizations
- `data/` — downloaded source dataset and generated summaries
- `Customer_Churn_Report.pdf` — project report
- `powerbi/` — dashboard build materials

## Results and reproducibility
Run the script against the source CSV to reproduce the metrics. Treat values in the report as provisional until they have been checked against the generated outputs. Oracle execution evidence and a Power BI `.pbix` file should only be described as completed after they have actually been created.

## Model evaluation checklist
- Confirm the target is encoded as 0 (retained) and 1 (churned).
- Keep a held-out test set separate from training and model selection.
- Review ROC-AUC alongside precision, recall and the class distribution.
- Compare performance with a simple baseline before interpreting model value.
- Re-run the tests after changing preprocessing or evaluation helpers.

## Limitations
This is an exploratory educational project, not a production churn-prediction service. Segment associations do not establish causation, and the analysis does not guarantee that a retention intervention will reduce churn.
