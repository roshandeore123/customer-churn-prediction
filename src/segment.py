import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from features import load_features

df = load_features()
pipe = joblib.load("models/xgb.joblib")["model"]
X = df.drop(columns=["customerID", "Churn"])

cv = StratifiedKFold(5, shuffle=True, random_state=42)
df["risk_score"] = cross_val_predict(pipe, X, df["Churn"], cv=cv,
                                     method="predict_proba")[:, 1]
df["risk_band"] = pd.cut(df["risk_score"], [0, 0.35, 0.65, 1],
                         labels=["Low", "Medium", "High"], include_lowest=True)

Z = StandardScaler().fit_transform(df[["tenure", "MonthlyCharges", "num_services"]])
df["cluster"] = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)

print(df.groupby("cluster")[["tenure", "MonthlyCharges", "num_services", "Churn"]].mean())
df["cluster_name"] = df["cluster"].map({
    0: "New low-spend", 1: "Loyal premium",
    2: "New high-bill", 3: "Loyal basic"})
df.to_csv("data/scored_customers.csv", index=False)