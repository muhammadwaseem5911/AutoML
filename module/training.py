import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from module.model import CLASSIFIERS, REGRESSORS, CLUSTERERS

def train_classification(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []

    for name, model in CLASSIFIERS.items():

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred)
        })

    return pd.DataFrame(results).sort_values("Accuracy", ascending=False)


def train_regression(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []

    for name, model in REGRESSORS.items():

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        results.append({
            "Model": name,
            "R2": r2_score(y_test, pred)
        })

    return pd.DataFrame(results).sort_values("R2", ascending=False)


def train_clusterers(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results = []

    for name, model in CLUSTERERS.items():

        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        results.append({
            "Model": name,
            "R2": r2_score(y_test, pred)
        })

    return pd.DataFrame(results).sort_values("R2", ascending=False)