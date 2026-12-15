"""
Bank Customer Churn Analysis — reproducible EDA
Student: Prateek Singh Rajput | Roll No.: 2500321530139
Run: pip install pandas numpy matplotlib seaborn requests
     python notebooks/analysis.py
The script downloads the public CSV if it is not already in data/.
"""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CHARTS = ROOT / "charts"
DATA.mkdir(exist_ok=True); CHARTS.mkdir(exist_ok=True)
CSV = DATA / "Churn_Modelling.csv"
URL = "https://raw.githubusercontent.com/pdt0208/Banking-Churn-Modelling/main/Churn_Modelling.csv"

if not CSV.exists():
    response = requests.get(URL, timeout=60)
    response.raise_for_status()
    CSV.write_bytes(response.content)

df = pd.read_csv(CSV)
print("Shape:", df.shape)
print("Missing values:\\n", df.isna().sum())
print("Exact duplicate rows:", df.duplicated().sum())
print("CustomerId duplicate count:", df["CustomerId"].duplicated().sum())

# Quality checks required by the college brief.
assert "Exited" in df.columns, "Target column Exited not found"
zero_balance_count = int((df["Balance"] == 0).sum())
missing_geography = int(df["Geography"].isna().sum())
age_q1, age_q3 = df["Age"].quantile([.25,.75])
age_iqr = age_q3-age_q1
age_low, age_high = age_q1-1.5*age_iqr, age_q3+1.5*age_iqr
age_outliers = int(((df["Age"] < age_low) | (df["Age"] > age_high)).sum())
print("Zero-balance rows (kept as valid values):", zero_balance_count)
print("Missing Geography rows:", missing_geography)
print(f"Age IQR fences: {age_low:.2f} to {age_high:.2f}; flagged rows: {age_outliers}")

# Remove only non-analytical identifiers; do not silently remove valid zero balances.
clean = df.drop(columns=[c for c in ["RowNumber","Surname"] if c in df.columns]).copy()
clean["Geography"] = clean["Geography"].fillna("Unknown")
clean["Age_Outlier_Flag"] = ((clean["Age"] < age_low) | (clean["Age"] > age_high)).astype(int)
clean["Age_Group"] = pd.cut(clean["Age"], bins=[0,29,39,49,59,np.inf],
    labels=["Under 30","30-39","40-49","50-59","60+"], right=True)
clean["Activity"] = clean["IsActiveMember"].map({1:"Active",0:"Inactive"})
clean["Churn_Status"] = clean["Exited"].map({1:"Churned",0:"Retained"})

def summary(col):
    out=(clean.groupby(col, dropna=False)["Exited"]
         .agg(Customers="count", Churned="sum").reset_index())
    out["Churn_Rate_pct"]=(100*out["Churned"]/out["Customers"]).round(2)
    return out.sort_values("Churn_Rate_pct",ascending=False)

kpi=pd.DataFrame([{
    "Customers":len(clean),"Retained":int((clean.Exited==0).sum()),
    "Churned":int(clean.Exited.sum()),"Churn_Rate_pct":round(100*clean.Exited.mean(),2)
}])
kpi.to_csv(DATA/"overall_kpis_recalculated.csv",index=False)
for col,name in [("Geography","geography"),("Activity","activity"),
                 ("NumOfProducts","product"),("Age_Group","age"),("Gender","gender")]:
    summary(col).to_csv(DATA/f"{name}_summary_recalculated.csv",index=False)

# Manual validation for three segments: direct numerator / denominator checks.
checks=[]
for col,val in [("Geography","Germany"),("Activity","Inactive"),("NumOfProducts",1)]:
    sub=clean[clean[col]==val]
    checks.append({"Segment":f"{col} = {val}","Customers":len(sub),
                   "Churned":int(sub.Exited.sum()),
                   "Calculated_Rate_pct":round(100*sub.Exited.mean(),2)})
pd.DataFrame(checks).to_csv(DATA/"manual_validation_recalculated.csv",index=False)

# Charts
plt.figure(figsize=(7,4)); k=kpi.iloc[0]
plt.bar(["Retained","Churned"],[k.Retained,k.Churned])
plt.title("Customer outcome distribution"); plt.ylabel("Customers")
plt.tight_layout(); plt.savefig(CHARTS/"outcome_distribution.png",dpi=180); plt.close()

for col,title,file in [("Geography","Churn rate by geography","geography_churn.png"),
                       ("Activity","Churn rate by activity status","activity_churn.png"),
                       ("NumOfProducts","Churn rate by product count","product_churn.png"),
                       ("Age_Group","Churn rate by age group","age_churn.png"),
                       ("Gender","Churn rate by gender","gender_churn.png")]:
    s=summary(col).sort_values(col)
    plt.figure(figsize=(7,4))
    plt.bar(s[col].astype(str),s.Churn_Rate_pct)
    plt.title(title); plt.ylabel("Churn rate (%)"); plt.xticks(rotation=15)
    plt.tight_layout(); plt.savefig(CHARTS/file,dpi=180); plt.close()

print("\\nOVERALL KPI\\n",kpi.to_string(index=False))
print("\\nMANUAL VALIDATION\\n",pd.DataFrame(checks).to_string(index=False))
print("\\nDone. Review the recalculated CSVs before final submission.")
