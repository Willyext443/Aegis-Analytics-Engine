import streamlit as st
from data_utils import target_column
from live_replay import prepare_alerts

def render(dataset):
    df = prepare_alerts(dataset, 160)
    target = target_column(df)
    st.subheader("Threat Dashboard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Events", len(df))
    c2.metric("Critical", int((df["severity"] == "Critical").sum()))
    c3.metric("High", int((df["severity"] == "High").sum()))
    c4.metric("Normal", int((df["severity"] == "Normal").sum()))

    visible = [c for c in [
        "event_id", "Timestamp", "_time", "timestamp", target,
        "network_model", "endpoint_model", "risk_score", "severity"
    ] if c in df.columns]
    st.dataframe(df[visible], use_container_width=True, hide_index=True)

    event_id = st.selectbox("Select event", df["event_id"].astype(str).tolist())
    row = df[df["event_id"].astype(str) == event_id].iloc[0]
    left, right = st.columns(2)

    with left:
        st.markdown("### Network Evidence")
        for key in ["Src IP","src_ip","srcip","Dst IP","dest_ip","dstip","Dst Port","dest_port","dsport","Protocol","protocol","proto"]:
            if key in row.index:
                st.write(f"**{key}:** {row[key]}")

    with right:
        st.markdown("### Endpoint Evidence")
        for key in ["endpoint_Hostname","endpoint_host","endpoint_hostname","endpoint_Image","endpoint_process_name","endpoint_program","endpoint_process","endpoint_CommandLine","endpoint_command_line","endpoint_message"]:
            if key in row.index:
                st.write(f"**{key}:** {row[key]}")

    st.markdown("### Fusion Decision")
    a, b, c = st.columns(3)
    a.metric("Risk Score", f"{row['risk_score']:.0%}")
    b.metric("Severity", row["severity"])
    c.metric("Activity", row[target])
