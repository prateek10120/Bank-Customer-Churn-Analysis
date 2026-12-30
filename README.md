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
pip install pandas numpy matplotlib requests
```

Run:

```bash
python notebooks/analysis.py
```

The script performs basic data-quality checks, creates segment summaries and saves charts and recalculated CSV files under `charts/` and `data/`.

## Oracle SQL
Open `sql/oracle_analysis.sql`, create the table in Oracle SQL Developer, import the source CSV with matching columns, and run the queries.

## Repository structure
- `notebooks/analysis.py` — reproducible exploratory analysis
- `sql/oracle_analysis.sql` — Oracle SQL table and analysis queries
- `charts/` — generated visualizations
- `data/` — downloaded source dataset and generated summaries
- `Customer_Churn_Report.pdf` — project report
- `powerbi/` — dashboard build materials

## Results and reproducibility
Run the script against the source CSV to reproduce the metrics. Treat values in the report as provisional until they have been checked against the generated outputs. Oracle execution evidence and a Power BI `.pbix` file should only be described as completed after they have actually been created.

## Limitations
This is an exploratory educational project, not a production churn-prediction service. Segment associations do not establish causation, and the analysis does not guarantee that a retention intervention will reduce churn.
