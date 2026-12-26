"""Tracking views use observed flow metadata, independently of model verdict."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pcap_processor import TRACK_COLUMNS

COLORS = {"Normal": "#16a34a", "DDoS": "#dc2626", "Not classified": "#94a3b8"}
CATEGORIES = list(COLORS)


def build_tracking(dataset, results):
    """Keep every extracted PCAP flow, including those ineligible for inference."""
    tracking = dataset[[c for c in TRACK_COLUMNS if c in dataset.columns]].copy()
    tracking.insert(0, "Flow ID", tracking.index + 1)
    predictions = results[["Flow ID", "Prediction", "Confidence (%)"]]
    tracking = tracking.merge(predictions, on="Flow ID", how="left", validate="one_to_one")
    tracking["Prediction"] = tracking["Prediction"].fillna("Not classified")
    return tracking


def endpoint_table(data, address):
    cols = [address, "Observed Flows", "Normal", "DDoS", "Not classified"]
    if address not in data:
        return pd.DataFrame(columns=cols)
    data = data.dropna(subset=[address]).copy()
    data = data[data[address].astype(str).str.strip().ne("")]
    if data.empty:
        return pd.DataFrame(columns=cols)
    counts = pd.crosstab(data[address],data["Prediction"]).reindex(columns=CATEGORIES,fill_value=0)
    counts["Observed Flows"] = counts[CATEGORIES].sum(axis=1)
    counts["DDoS Rate of Classified (%)"] = (100*counts["DDoS"] /
        (counts["Normal"]+counts["DDoS"]).replace(0,float("nan"))).round(2)
    grouped = data.groupby(address)
    peer = "Destination IP" if address=="Source IP" else "Source IP"
    if peer in data: counts["Unique Peers"] = grouped[peer].nunique()
    if "Destination Port" in data: counts["Unique Destination Ports"] = grouped["Destination Port"].nunique()
    if "Packet Count" in data: counts["Packets"] = grouped["Packet Count"].sum()
    for flag in ["SYN Packets","SYN-ACK Packets","RST Packets"]:
        if flag in data: counts[flag]=grouped[flag].sum()
    return counts.reset_index().sort_values(["DDoS","Observed Flows"],ascending=False)


def render_tracking(data, capture_stats, export_csv):
    st.header("Traffic Tracking")
    st.caption("Investigate observed endpoints, flow timing, protocols and source-to-destination communication.")
    st.info("Source/destination follow the observed first packet of each flow. They do not establish attacker or victim identity.")
    if capture_stats:
        c1,c2,c3,c4=st.columns(4)
        for c,label,key in zip([c1,c2,c3,c4],
                ["Captured Packets","Tracked IP Packets","Skipped Packets","Tracking-only Flows"],
                ["packets_total","packets_tracked","packets_skipped",None]):
            c.metric(label, f"{capture_stats[key] if key else int(data['Prediction'].eq('Not classified').sum()):,}")
        st.caption(f"Capture: {capture_stats['capture_start']} to {capture_stats['capture_end']} (MYT). "
                   f"Truncated packets: {capture_stats['truncated_packets']:,}; out-of-order timestamps: "
                   f"{capture_stats['out_of_order_packets']:,}.")
    else:
        st.caption("CSV tracking uses only metadata present in uploaded records; no IP or timestamp is invented.")
    if not any(c in data.columns for c in ["Source IP","Destination IP","Timestamp","Protocol"]):
        st.warning("This CSV contains no endpoint, timestamp or protocol metadata. Upload a PCAP/PCAPNG or an enriched CSV.")
        return
    c1,c2,c3=st.columns(3)
    c1.metric("Unique Flow Source IPs", f"{data['Source IP'].nunique():,}" if "Source IP" in data else "N/A")
    c2.metric("Unique Flow Destination IPs", f"{data['Destination IP'].nunique():,}" if "Destination IP" in data else "N/A")
    c3.metric("Sources with Predicted DDoS", f"{data.loc[data['Prediction'].eq('DDoS'),'Source IP'].nunique():,}" if "Source IP" in data else "N/A")
    status = st.selectbox("Filter traffic", ["All flows", *CATEGORIES], key="tracking_status")
    view = data if status=="All flows" else data[data["Prediction"].eq(status)]
    tabs=st.tabs(["Endpoints","Traffic Timeline","Communications","Tracking Records"])
    with tabs[0]:
        for column in ["Source IP","Destination IP"]:
            st.subheader(f"Flow {column} summary")
            table=endpoint_table(view,column)
            if table.empty:
                st.info(f"No {column.lower()} data for this selection.")
                continue
            top=table.head(15)
            fig=px.bar(top,x=column,y=CATEGORIES,color_discrete_sequence=[COLORS[c] for c in CATEGORIES],
                       labels={"value":"Observed flows","variable":"Prediction"},barmode="stack")
            fig.update_xaxes(type="category")
            st.plotly_chart(fig,use_container_width=True)
            st.dataframe(table,hide_index=True,use_container_width=True)
            st.download_button(f"Download {column} Summary",export_csv(table),
                               file_name=f"{column.replace(' ','_')}_Summary.csv",mime="text/csv")
        if "Protocol" in view:
            st.subheader("Protocol distribution")
            protocol=view.groupby(["Protocol","Prediction"],dropna=True).size().reset_index(name="Observed Flows")
            if not protocol.empty:
                fig=px.bar(protocol,x="Protocol",y="Observed Flows",color="Prediction",color_discrete_map=COLORS,barmode="stack")
                st.plotly_chart(fig,use_container_width=True)
        if "SYN Packets" in view:
            st.subheader("Observed TCP flags")
            cols=st.columns(3)
            for col,flag in zip(cols,["SYN Packets","SYN-ACK Packets","RST Packets"]):
                col.metric(flag,f"{int(view[flag].sum()):,}")
            if int(view["SYN Packets"].sum()) > 0 and int(view["SYN-ACK Packets"].sum()) == 0:
                st.warning("SYN packets are visible but no SYN-ACK was observed in this selection. Investigate incomplete connections, filtering, one-way captures or unusual SYN activity; this is not a confirmed attack.")
            st.caption("TCP flags include traffic in both directions and retransmissions. Counts alone do not prove a scan, flood or successful handshake.")
        st.caption("Unique destination ports and peers help identify unusual communication patterns even when the DDoS model predicts Normal.")
    with tabs[1]:
        if "Timestamp" not in view:
            st.info("No flow timestamps are available.")
        else:
            # Capture ISO times include timezone; naive CIC CSV timestamps are interpreted as UTC.
            times=pd.to_datetime(view["Timestamp"],format="mixed",errors="coerce",dayfirst=not bool(capture_stats),utc=True)
            if not capture_stats:
                st.caption("CSV timestamps without a timezone are interpreted as UTC; verify the original dataset timezone.")
            times=times.dt.tz_convert("Asia/Kuala_Lumpur")
            timed=view.assign(Time=times).dropna(subset=["Time"])
            if timed.empty:
                st.info("No parseable timestamps are available.")
            else:
                interval=st.selectbox("Flow-start time interval",["1 second","10 seconds","1 minute","5 minutes"],index=1)
                freq={"1 second":"s","10 seconds":"10s","1 minute":"min","5 minutes":"5min"}[interval]
                timed=timed.assign(Time=timed["Time"].dt.floor(freq))
                timeline=timed.groupby(["Time","Prediction"]).size().reset_index(name="Flow Starts").sort_values("Time")
                fig=px.bar(timeline,x="Time",y="Flow Starts",color="Prediction",color_discrete_map=COLORS,barmode="stack")
                fig.update_layout(xaxis_title="Capture time (MYT)")
                st.plotly_chart(fig,use_container_width=True)
                st.caption("Counts represent flow start times, not packets per interval. Empty intervals may have no flow starts.")
                st.download_button("Download timeline",export_csv(timeline),file_name="Flow_Start_Timeline.csv",mime="text/csv")
    with tabs[2]:
        if not {"Source IP","Destination IP"}.issubset(view.columns):
            st.info("Both source and destination IP addresses are required.")
        else:
            pairs=view.dropna(subset=["Source IP","Destination IP"]).groupby(["Source IP","Destination IP","Prediction"]).size().reset_index(name="Flows")
            if pairs.empty:
                st.info("No communication pairs match the filter.")
            else:
                pair_totals=pairs.groupby(["Source IP","Destination IP"])["Flows"].sum().nlargest(20).reset_index()
                top=pairs.merge(pair_totals[["Source IP","Destination IP"]],on=["Source IP","Destination IP"])
                sources=list(top["Source IP"].unique()); destinations=list(top["Destination IP"].unique())
                src_idx={v:i for i,v in enumerate(sources)};dst_idx={v:i+len(sources) for i,v in enumerate(destinations)}
                fig=go.Figure(go.Sankey(node=dict(label=[f"Src {v}" for v in sources]+[f"Dst {v}" for v in destinations],
                    pad=14,thickness=15,color=["#2563eb"]*len(sources)+["#0d9488"]*len(destinations)),
                    link=dict(source=top["Source IP"].map(src_idx),target=top["Destination IP"].map(dst_idx),
                              value=top["Flows"],color=top["Prediction"].map({"Normal":"rgba(22,163,74,.35)","DDoS":"rgba(220,38,38,.55)","Not classified":"rgba(148,163,184,.45)"}))))
                fig.update_layout(height=550,margin=dict(l=8,r=8,t=8,b=8))
                st.plotly_chart(fig,use_container_width=True)
                st.caption("Top 20 endpoint pairs by flow count. Link widths show flow count, not byte volume.")
                st.dataframe(pairs.sort_values("Flows",ascending=False),hide_index=True,use_container_width=True)
                st.download_button("Download communication pairs",export_csv(pairs),file_name="Communication_Pairs.csv",mime="text/csv")
    with tabs[3]:
        filtered=view.copy()
        for column in ["Source IP","Destination IP","Source Port","Destination Port","Protocol"]:
            if column in filtered:
                value=st.text_input(f"Search {column}",key=f"track_filter_{column}")
                if value.strip():
                    if column.endswith("Port") and value.strip().isdigit():
                        filtered=filtered[pd.to_numeric(filtered[column],errors="coerce").eq(int(value.strip()))]
                    else:
                        filtered=filtered[filtered[column].astype(str).str.strip().str.casefold().eq(value.strip().casefold())]
        st.metric("Matching observed flows",f"{len(filtered):,}")
        st.dataframe(filtered.head(5000),hide_index=True,use_container_width=True,height=430)
        st.caption(f"Showing up to 5,000 rows; downloads contain all {len(filtered):,} matching flows.")
        st.download_button("Download Tracking Records",export_csv(filtered),file_name="Traffic_Tracking_Records.csv",mime="text/csv")
