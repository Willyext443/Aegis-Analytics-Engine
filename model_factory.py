from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans

def build_model(name: str):
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=42, n_jobs=-1
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        )
    if name == "Isolation Forest":
        return IsolationForest(
            n_estimators=100, contamination="auto",
            random_state=42, n_jobs=-1
        )
    if name == "K-Means":
        return KMeans(n_clusters=2, n_init=10, random_state=42)
    raise ValueError(f"Unknown model: {name}")
