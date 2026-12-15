# Bank Customer Churn Analysis
**Student:** Prateek Singh Rajput  
**Roll No.:** 2500321530139  
**Programme:** B.Tech CSE-AIML  
**Project Topic:** 8 — Bank Customer Churn Analysis

## Dataset
Bank Customer Churn Modelling (`Churn_Modelling.csv`), a public 10,000-record dataset.
Source mirror: https://github.com/pdt0208/Banking-Churn-Modelling/blob/main/Churn_Modelling.csv
Raw download URL used by the analysis script:
https://raw.githubusercontent.com/pdt0208/Banking-Churn-Modelling/main/Churn_Modelling.csv

The CSV is downloaded by `notebooks/analysis.py` when first run. The target is `Exited` (1 = churned, 0 = retained).

## Run Python analysis
```bash
pip install pandas numpy matplotlib requests
python notebooks/analysis.py
```
The script creates recalculated summary CSVs, manual validation for three segments, and PNG charts. Compare those outputs with the report before submission.

## Oracle SQL
Open `sql/oracle_analysis.sql`. Create the table in Oracle SQL Developer, import the CSV with matching columns, then execute the queries. Save screenshots of successful execution for evidence.

## Power BI
Follow `powerbi/POWER_BI_BUILD_GUIDE.txt` and save the completed `.pbix` file in the `powerbi/` folder.

## Current completion status
- Report, Python script, SQL script, dashboard specification and README: included.
- Dataset CSV: downloaded by the script when internet is available; not embedded in this archive.
- Oracle execution evidence and PBIX: must be generated in Oracle SQL Developer and Power BI Desktop.
- GitHub repository: not created automatically. Create a public repository and add its real URL to the report after upload.

## Results provenance
The report's benchmark figures are from prior analytical summaries for the standard public dataset. Re-run the included script to independently recalculate all metrics from the CSV. Do not submit benchmark figures as verified execution results until the recalculated files match.
