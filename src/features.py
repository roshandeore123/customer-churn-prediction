import pandas as pd
from db import engine

SERVICES = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]

def load_features():
    df = pd.read_sql("SELECT * FROM customers", engine)
    df["tenure_group"] = pd.cut(df["tenure"], [-1, 12, 24, 48, 72],
                                labels=["0-12", "13-24", "25-48", "49-72"]).astype(str)
    df["num_services"] = (df[SERVICES] == "Yes").sum(axis=1)
    df["avg_monthly_spend"] = df["TotalCharges"] / df["tenure"].clip(lower=1)
    df["auto_payment"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    return df

if __name__ == "__main__":
    df = load_features()
    print(df.shape)
    print(df[["tenure", "tenure_group", "num_services",
              "avg_monthly_spend", "auto_payment"]].head())