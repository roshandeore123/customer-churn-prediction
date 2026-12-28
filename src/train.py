import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
from features import load_features

df = load_features()
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"]
num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
prep = ColumnTransformer([
    ("num", StandardScaler(), num),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
], verbose_feature_names_out=False)

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y,
                                      random_state=42)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
ratio = (ytr == 0).sum() / (ytr == 1).sum()

models = {
    "logreg": (LogisticRegression(max_iter=2000, class_weight="balanced"),
               {"m__C": [0.01, 0.1, 1, 10]}),
    "rf": (RandomForestClassifier(class_weight="balanced", random_state=42),
           {"m__n_estimators": [200, 400], "m__max_depth": [5, 8, 12],
            "m__min_samples_leaf": [1, 5, 10]}),
    "xgb": (XGBClassifier(scale_pos_weight=ratio, eval_metric="logloss",
                          random_state=42),
            {"m__n_estimators": [100, 200, 400], "m__max_depth": [2, 3, 4],
             "m__learning_rate": [0.01, 0.05, 0.1],
             "m__subsample": [0.8, 1.0]}),
}

for name, (model, grid) in models.items():
    search = RandomizedSearchCV(Pipeline([("prep", prep), ("m", model)]), grid,
                                n_iter=15 if name != "logreg" else 4,
                                scoring="roc_auc", cv=cv, random_state=42,
                                n_jobs=-1)
    search.fit(Xtr, ytr)
    best = search.best_estimator_

    oof = cross_val_predict(best, Xtr, ytr, cv=cv, method="predict_proba")[:, 1]
    _, rec, thr = precision_recall_curve(ytr, oof)
    t = thr[np.where(rec[:-1] >= 0.72)[0][-1]]

    p = best.predict_proba(Xte)[:, 1]
    print(name, "CV AUC", round(search.best_score_, 3),
          "Test AUC", round(roc_auc_score(yte, p), 3),
          "threshold", round(float(t), 2))
    print(classification_report(yte, p >= t))
    joblib.dump({"model": best, "threshold": float(t)}, f"models/{name}.joblib")