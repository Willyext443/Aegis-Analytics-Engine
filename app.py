import streamlit as st
from data_utils import DATASETS
from dashboard.threat_dashboard import render as render_threats
from dashboard.model_details import render as render_models
from dashboard.live_monitor import render as render_live

st.set_page_config(
    page_title="Aegis Analytics Engine",
    page_icon="🛡️",
    layout="wide",
)
st.title("🛡️ Aegis Analytics Engine")
st.caption("Correlated network and endpoint SOC analytics")

dataset = st.sidebar.selectbox("Dataset", DATASETS)
page = st.sidebar.radio("View", ["Threat Dashboard","Model Details","Live Monitor"])

if page == "Threat Dashboard":
    render_threats(dataset)
elif page == "Model Details":
    render_models()
else:
    render_live(dataset)
