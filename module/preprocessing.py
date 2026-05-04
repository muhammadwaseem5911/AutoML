import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess(df, target=None):

    df = df.copy()

    for col in df.select_dtypes("object").columns:
        if col != target:
            df[col] = LabelEncoder().fit_transform(df[col].astype(str))

    df.fillna(df.median(numeric_only=True), inplace=True)

    if target:
        X = df.drop(columns=[target])
        y = df[target]

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        return X, y

    return df