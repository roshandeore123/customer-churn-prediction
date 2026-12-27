import pandas as pd
from db import engine

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
assert df["customerID"].is_unique

df.to_sql("customers", engine, if_exists="replace", index=False)
print(df.shape, df["Churn"].mean())