from pathlib import Path
import json
import pandas as pd
import streamlit as st
import plotly.express as px

def render():
    st.subheader("Model Details")
    metrics_path = Path("data/outputs/all_model_metrics.csv")
    if not metrics_path.exists():
        st.info("Run `python pipeline.py` first.")
        return

    df = pd.read_csv(metrics_path)
    model = st.selectbox("Model", ["Random Forest","Decision Tree","Isolation Forest","K-Means"])
    dataset = st.selectbox("Dataset", sorted(df["Dataset"].unique()))
    source = st.selectbox("Source", ["network","endpoint"])

    selected = df[
        (df["Model"] == model)
        & (df["Dataset"] == dataset)
        & (df["Source"] == source)
    ]
    if selected.empty:
        st.warning("No matching result.")
        return
    row = selected.iloc[0]

    if model == "K-Means":
        c1, c2 = st.columns(2)
        c1.metric("Silhouette", f"{row['Silhouette']:.3f}")
        c2.metric("Time", f"{row['Processing Time (s)']:.3f}s")
    else:
        cols = st.columns(5)
        for col, name in zip(cols, ["Accuracy","Precision","Recall","F1","Processing Time (s)"]):
            col.metric(name, f"{row[name]:.3f}")

    subset = df[(df["Dataset"] == dataset) & (df["Source"] == source)]
    st.dataframe(
        subset[["Model","Accuracy","Precision","Recall","F1","Silhouette","Processing Time (s)"]],
        use_container_width=True, hide_index=True
    )
    chart = subset.melt(
        id_vars=["Model"], value_vars=["Accuracy","Precision","Recall","F1"],
        var_name="Metric", value_name="Score"
    )
    st.plotly_chart(
        px.bar(chart, x="Model", y="Score", color="Metric", barmode="group"),
        use_container_width=True
    )

    best_path = Path("data/outputs/best_models.json")
    if best_path.exists():
        st.markdown("### Best Selected Models")
        st.json(json.loads(best_path.read_text(encoding="utf-8")))
