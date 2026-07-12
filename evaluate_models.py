from pathlib import Path
import pandas as pd

def evaluate():
    source = Path("data/outputs/all_model_metrics.csv")
    if not source.exists():
        raise FileNotFoundError("Run train_models.py first.")
    df = pd.read_csv(source)
    df["Selection Score"] = df["F1"].fillna(df["Silhouette"]).fillna(0)
    ranked = df.sort_values(["Source", "Selection Score"], ascending=[True, False])
    ranked.to_csv("data/outputs/ranked_model_metrics.csv", index=False)
    return ranked

if __name__ == "__main__":
    print(evaluate().to_string(index=False))
