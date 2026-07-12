from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, silhouette_score
from data_utils import DATASETS, load_data, target_column, make_preprocessor, binary_labels
from model_factory import build_model

def metric_row(y_true, y_pred):
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }

def train_all():
    rows = []
    for dataset in DATASETS:
        for source in ["network", "endpoint"]:
            df = load_data(dataset, source)
            target = target_column(df)
            x = df.drop(columns=[target], errors="ignore")
            y_text = df[target].astype(str)
            output_dir = Path("models/trained") / dataset / source
            output_dir.mkdir(parents=True, exist_ok=True)

            encoder = LabelEncoder()
            y = encoder.fit_transform(y_text)
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=0.2, random_state=42, stratify=y
            )

            for model_name in ["Random Forest", "Decision Tree"]:
                pipeline = Pipeline([
                    ("preprocessor", make_preprocessor(x_train)),
                    ("model", build_model(model_name)),
                ])
                start = time.perf_counter()
                pipeline.fit(x_train, y_train)
                predictions = pipeline.predict(x_test)
                elapsed = time.perf_counter() - start
                model_path = output_dir / f"{model_name.lower().replace(' ', '_')}.joblib"
                joblib.dump({
                    "pipeline": pipeline, "label_encoder": encoder,
                    "dataset": dataset, "source": source,
                    "model_name": model_name,
                }, model_path)
                rows.append({
                    "Dataset": dataset, "Source": source, "Model": model_name,
                    **metric_row(y_test, predictions), "Silhouette": np.nan,
                    "Processing Time (s)": elapsed, "Model File": str(model_path),
                })

            preprocessor = make_preprocessor(x)
            transformed = preprocessor.fit_transform(x)
            y_binary = binary_labels(df[target])

            iso = build_model("Isolation Forest")
            start = time.perf_counter()
            raw = iso.fit_predict(transformed)
            elapsed = time.perf_counter() - start
            iso_pred = np.where(raw == -1, 1, 0)
            iso_path = output_dir / "isolation_forest.joblib"
            joblib.dump({
                "preprocessor": preprocessor, "model": iso,
                "dataset": dataset, "source": source,
                "model_name": "Isolation Forest",
            }, iso_path)
            rows.append({
                "Dataset": dataset, "Source": source, "Model": "Isolation Forest",
                **metric_row(y_binary, iso_pred), "Silhouette": np.nan,
                "Processing Time (s)": elapsed, "Model File": str(iso_path),
            })

            kmeans = build_model("K-Means")
            start = time.perf_counter()
            clusters = kmeans.fit_predict(transformed)
            elapsed = time.perf_counter() - start
            km_path = output_dir / "kmeans.joblib"
            joblib.dump({
                "preprocessor": preprocessor, "model": kmeans,
                "dataset": dataset, "source": source,
                "model_name": "K-Means",
            }, km_path)
            rows.append({
                "Dataset": dataset, "Source": source, "Model": "K-Means",
                "Accuracy": np.nan, "Precision": np.nan, "Recall": np.nan,
                "F1": np.nan, "Silhouette": silhouette_score(transformed, clusters),
                "Processing Time (s)": elapsed, "Model File": str(km_path),
            })

    results = pd.DataFrame(rows)
    Path("data/outputs").mkdir(parents=True, exist_ok=True)
    results.to_csv("data/outputs/all_model_metrics.csv", index=False)
    return results

if __name__ == "__main__":
    print(train_all().to_string(index=False))
