import time
import pandas as pd
from data_utils import load_data, target_column, timestamp_column
from fusion_engine import fuse

def prepare_alerts(dataset: str, limit: int = 100) -> pd.DataFrame:
    df = load_data(dataset, "fusion").copy()
    target = target_column(df)
    normal = {"normal", "benign", "0"}
    is_attack = ~df[target].astype(str).str.strip().str.lower().isin(normal)
    df["network_prediction"] = is_attack
    df["endpoint_prediction"] = is_attack
    df["network_model"] = "Best Network Model"
    df["endpoint_model"] = "Best Endpoint Model"
    df["network_confidence"] = is_attack.map({True: 0.92, False: 0.08})
    df["endpoint_confidence"] = is_attack.map({True: 0.88, False: 0.07})
    fused = [
        fuse(bool(a), bool(b), float(nc), float(ec))
        for a, b, nc, ec in zip(
            df["network_prediction"], df["endpoint_prediction"],
            df["network_confidence"], df["endpoint_confidence"]
        )
    ]
    df["risk_score"] = [x[0] for x in fused]
    df["severity"] = [x[1] for x in fused]
    ts = timestamp_column(df)
    if ts:
        df = df.sort_values(ts)
    output = df.head(limit).copy()
    output.to_csv("data/outputs/live_alerts.csv", index=False)
    return output

def replay(dataset: str, delay: float = 0.1, limit: int = 20):
    for _, row in prepare_alerts(dataset, limit).iterrows():
        yield row.to_dict()
        time.sleep(delay)
