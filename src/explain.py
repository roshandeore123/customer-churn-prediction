import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from features import load_features

# Load the trained XGBoost pipeline
pipe = joblib.load("models/xgb.joblib")["model"]
# Same inputs used in training
X = load_features().drop(columns=["customerID", "Churn"])
# Separate preprocessing from the model
prep, model = pipe.named_steps["prep"], pipe.named_steps["m"]
# Scale and encode the data
Xt = prep.transform(X)
names = prep.get_feature_names_out()

# SHAP value = each feature's push on each customer's score
sv = shap.TreeExplainer(model).shap_values(Xt)

# Print the 10 strongest features
importance = pd.Series(np.abs(sv).mean(axis=0), index=names)
print(importance.sort_values(ascending=False).head(10))

# Save the chart
shap.summary_plot(sv, Xt, feature_names=names, show=False)
plt.tight_layout()
plt.savefig("reports/shap_summary.png", dpi=150)
print("Saved SHAP summary chart to reports/shap_summary.png")