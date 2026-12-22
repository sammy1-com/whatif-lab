"""Fit a quick model on any table and make it explorable."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder


def demo_frame():
    d = load_diabetes(as_frame=True)
    df = d.data.rename(columns={"s1": "total_chol", "s2": "ldl", "s3": "hdl", "s4": "chol_ratio", "s5": "log_triglycerides", "s6": "glucose"})
    df["progression"] = d.target
    return df  # features are mean-centred and scaled already, which is how sklearn ships them


def is_classification(y):
    return y.dtype == object or str(y.dtype) == "category" or y.dtype == bool or y.nunique() <= 6


def fit(df, target, seed=0):
    df = df.dropna(subset=[target]).copy()
    y = df[target]
    X = df.drop(columns=target)
    X = X.loc[:, X.nunique() > 1]
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in X.columns if c not in num and X[c].nunique() <= 30]
    X = X[num + cat]
    clf = is_classification(y)

    pre = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(handle_unknown="ignore")), cat),
    ])
    est = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed) if clf \
        else RandomForestRegressor(n_estimators=200, min_samples_leaf=3, n_jobs=-1, random_state=seed)
    pipe = Pipeline([("pre", pre), ("model", est)])

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    if clf:
        scores = {"Accuracy": accuracy_score(yte, pred), "Most common class": float((yte == yte.mode()[0]).mean())}
    else:
        scores = {"R²": r2_score(yte, pred), "Typical error": mean_absolute_error(yte, pred)}

    imp = permutation_importance(pipe, Xte, yte, n_repeats=5, random_state=seed, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    return {"pipe": pipe, "X": X, "y": y, "clf": clf, "scores": scores, "importance": importance, "num": num, "cat": cat}


def baseline_row(X):
    row = {}
    for c in X.columns:
        row[c] = X[c].median() if pd.api.types.is_numeric_dtype(X[c]) else X[c].mode()[0]
    return pd.DataFrame([row])


def predict_row(m, row):
    if m["clf"]:
        p = m["pipe"].predict_proba(row)[0]
        return pd.Series(p, index=m["pipe"].classes_)
    return float(m["pipe"].predict(row)[0])


def sweep(m, row, col, points=40):
    """Prediction as one numeric column moves across its range, everything else held at `row`."""
    X = m["X"]
    grid = np.linspace(X[col].quantile(0.02), X[col].quantile(0.98), points)
    rows = pd.concat([row] * points, ignore_index=True)
    rows[col] = grid
    if m["clf"]:
        proba = m["pipe"].predict_proba(rows)
        top = list(m["pipe"].classes_)[int(np.argmax(m["pipe"].predict_proba(row)[0]))]
        return pd.DataFrame({col: grid, "prediction": proba[:, list(m["pipe"].classes_).index(top)]}), f"chance of {top}"
    return pd.DataFrame({col: grid, "prediction": m["pipe"].predict(rows)}), "predicted value"
