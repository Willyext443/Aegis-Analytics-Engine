from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASETS = ["CSE-CIC-IDS2018", "BOTSv3", "UNSW-NB15", "NSL-KDD"]

def load_data(dataset: str, source: str) -> pd.DataFrame:
    filenames = {
        "network": "network_events.csv",
        "endpoint": "endpoint_syslog.csv",
        "fusion": "correlated_fusion.csv",
    }
    path = Path("data/sample") / dataset / filenames[source]
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)

def target_column(df: pd.DataFrame) -> str:
    for name in ["Label", "label", "attack_cat", "class"]:
        if name in df.columns:
            return name
    raise ValueError("No target column found")

def timestamp_column(df: pd.DataFrame):
    for name in ["Timestamp", "_time", "timestamp"]:
        if name in df.columns:
            return name
    return None

def make_preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric = x.select_dtypes(include="number").columns.tolist()
    categorical = x.select_dtypes(exclude="number").columns.tolist()
    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop")

def binary_labels(series: pd.Series):
    normal = {"normal", "benign", "0"}
    return series.astype(str).str.strip().str.lower().apply(
        lambda value: 0 if value in normal else 1
    ).to_numpy()
