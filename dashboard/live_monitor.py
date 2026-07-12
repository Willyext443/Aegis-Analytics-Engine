import time
import pandas as pd
import streamlit as st
from live_replay import prepare_alerts

def render(dataset):
    st.subheader("Simulated Live SOC Monitor")
    limit = st.slider("Events", 5, 100, 20)
    delay = st.slider("Delay per event (seconds)", 0.0, 1.0, 0.1, 0.1)

    if st.button("Start Replay"):
        alerts = prepare_alerts(dataset, limit)
        placeholder = st.empty()
        shown = []
        for _, row in alerts.iterrows():
            shown.append(row)
            current = pd.DataFrame(shown)
            cols = [c for c in [
                "event_id","network_model","endpoint_model","risk_score","severity"
            ] if c in current.columns]
            placeholder.dataframe(
                current[cols], use_container_width=True, hide_index=True
            )
            time.sleep(delay)
        st.success("Replay completed.")
