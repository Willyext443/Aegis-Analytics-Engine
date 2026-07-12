from pathlib import Path
import json
import shutil
import pandas as pd

def select_best():
    ranked = Path("data/outputs/ranked_model_metrics.csv")
    if not ranked.exists():
        raise FileNotFoundError("Run evaluate_models.py first.")
    df = pd.read_csv(ranked)
    best_dir = Path("models/trained/best")
    best_dir.mkdir(parents=True, exist_ok=True)
    selections = {}

    for source in ["network", "endpoint"]:
        candidates = df[(df["Source"] == source) & (df["Model"] != "K-Means")]
        best = candidates.sort_values(
            ["Selection Score", "Accuracy"], ascending=False
        ).iloc[0]
        destination = best_dir / f"best_{source}_model.joblib"
        shutil.copy2(best["Model File"], destination)
        selections[source] = {
            "dataset": best["Dataset"], "model": best["Model"],
            "accuracy": float(best["Accuracy"]),
            "precision": float(best["Precision"]),
            "recall": float(best["Recall"]),
            "f1": float(best["F1"]),
            "selection_score": float(best["Selection Score"]),
            "processing_time_s": float(best["Processing Time (s)"]),
            "model_file": str(destination),
        }

    Path("data/outputs/best_models.json").write_text(
        json.dumps(selections, indent=2), encoding="utf-8"
    )
    return selections

if __name__ == "__main__":
    print(json.dumps(select_best(), indent=2))
