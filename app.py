import hashlib
import io
import json
import sqlite3
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pcap_processor import extract_pcap, prepare_model_features, FEATURES as PCAP_FEATURES
from traffic_tracking import build_tracking, endpoint_table, render_tracking

st.set_page_config(
    page_title="Intelligent Network Traffic Monitoring",
    page_icon=":material/shield:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "scan_history_rf_provisional.db"
RESULTS_DIR = BASE_DIR / "scan_results_rf_provisional"
COLORS = {"Normal": "#16a34a", "Attack": "#dc2626"}
MYT = timezone(timedelta(hours=8))

# Embedded vector artwork: no external images or additional packages needed.
BRAND_LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 48" width="48" height="48">
  <rect width="48" height="48" rx="10" fill="#2563eb"/>
  <path d="M24 8 L38 14 V24 Q38 34 24 40 Q10 34 10 24 V14 Z"
        stroke="#ffffff" stroke-width="1.7" fill="none"/>
  <path d="M17 19 L24 27 L31 19 M24 27 V33" stroke="#ffffff"
        stroke-width="1.8" stroke-linecap="round" fill="none"/>
  <g fill="#ffffff">
    <circle cx="17" cy="19" r="2.5"/>
    <circle cx="31" cy="19" r="2.5"/>
    <circle cx="24" cy="27" r="2.5"/>
    <circle cx="24" cy="33" r="2.5"/>
  </g>
</svg>"""

NETWORK_DIAGRAM = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 135" width="180" height="135">
  <g stroke="#8392a8" stroke-width="1.5" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path d="M90 42 V65 H35 V93 M90 65 H145 V93 M90 65 V100"/>
    <rect x="66" y="10" width="48" height="32" rx="4"/>
    <path d="M75 20 H105 M75 30 H105"/>
    <rect x="15" y="93" width="40" height="27" rx="3"/>
    <path d="M35 120 V127 M24 127 H46"/>
    <rect x="125" y="93" width="40" height="27" rx="3"/>
    <path d="M145 120 V127 M134 127 H156"/>
    <rect x="69" y="100" width="42" height="22" rx="3"/>
  </g>
  <g fill="#2563eb">
    <circle cx="76" cy="20" r="2.5"/>
    <circle cx="76" cy="30" r="2.5"/>
    <circle cx="90" cy="65" r="4"/>
    <rect x="78" y="108" width="4" height="5" rx="1"/>
    <rect x="86" y="108" width="4" height="5" rx="1"/>
    <rect x="94" y="108" width="4" height="5" rx="1"/>
    <rect x="102" y="108" width="4" height="5" rx="1"/>
  </g>
  <circle cx="35" cy="93" r="3.5" fill="#16a34a"/>
  <circle cx="145" cy="93" r="3.5" fill="#16a34a"/>
</svg>"""

st.markdown("""
<style>
.block-container {max-width:1500px;padding-top:2.5rem;padding-bottom:2rem}
[data-testid="stSidebar"] {border-right:1px solid rgba(128,128,128,.18)}
[data-testid="stSidebar"] .stButton button {
  width:100%;min-height:44px;border-radius:6px;
  justify-content:flex-start;font-weight:500;padding-left:14px;
}
[data-testid="stSidebar"] button[kind="primary"] {
  background:#2563eb;border-color:#2563eb;color:white;
}
[data-testid="stMetric"] {
  border:1px solid rgba(128,128,128,.22);border-radius:9px;
  padding:16px;min-height:105px;
}
[data-testid="stMetricValue"] {font-size:27px;font-weight:650}
.stButton button,.stDownloadButton button {border-radius:6px}
h1 {font-size:29px!important} h2 {font-size:24px!important}
h3 {font-size:18px!important}
</style>
""", unsafe_allow_html=True)

# Load only the trusted model files created in your own Colab notebook.
@st.cache_resource
def load_model():
    model = joblib.load(BASE_DIR / "Final_Random_Forest_Model.pkl")
    features = list(joblib.load(BASE_DIR / "Selected_Network_Features.pkl"))
    if list(model.classes_) != [0, 1]:
        raise ValueError("Expected model labels 0 (Normal) and 1 (Attack).")
    if getattr(model, "n_features_in_", len(features)) != len(features):
        raise ValueError("The model and feature list do not match.")
    if hasattr(model, "feature_names_in_") and list(model.feature_names_in_) != features:
        raise ValueError("Feature names or order do not match the trained model.")
    profile = json.loads((BASE_DIR / "Model_Profile.json").read_text(encoding="utf-8"))
    if profile.get("features") != features or features != PCAP_FEATURES:
        raise ValueError("Model profile, model and feature extractor must come from the same version.")
    return model, features, profile

try:
    model, selected_features, model_profile = load_model()
except Exception as exc:
    st.error(f"Unable to load trained model: {exc}")
    st.stop()

# Persistent history: metadata in SQLite, full results in compressed CSV files.
def init_history():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS scans (
                scan_id TEXT PRIMARY KEY,
                file_name TEXT NOT NULL,
                analyzed_time TEXT NOT NULL,
                original_count INTEGER NOT NULL,
                removed_count INTEGER NOT NULL,
                total INTEGER NOT NULL,
                normal INTEGER NOT NULL,
                ddos INTEGER NOT NULL,
                prediction_time REAL NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        columns = {r[1] for r in conn.execute("PRAGMA table_info(scans)")}
        if "capture_json" not in columns:
            conn.execute("ALTER TABLE scans ADD COLUMN capture_json TEXT")


def statistics(results):
    total = len(results)
    normal = int(results["Prediction"].eq("Normal").sum())
    ddos = int(results["Prediction"].eq("Attack").sum())
    return total, normal, ddos, 100 * ddos / total if total else 0.0

def result_path(scan_id):
    # IDs are generated locally, never taken from filenames or file uploads.
    if uuid.UUID(hex=scan_id).hex != scan_id:
        raise ValueError("Invalid scan identifier.")
    return RESULTS_DIR / f"{scan_id}.csv.gz"

def tracking_path(scan_id):
    return result_path(scan_id).with_name(f"{scan_id}_tracking.csv.gz")


def save_scan(file_name, analyzed_time, original_count, removed_count,
              results, prediction_time, tracking=None, capture_stats=None):
    scan_id = uuid.uuid4().hex
    path = result_path(scan_id)
    temporary = path.with_suffix(".tmp")
    track_path = tracking_path(scan_id)
    track_temp = track_path.with_suffix(".tmp")
    total, normal, ddos, _ = statistics(results)
    try:
        results.to_csv(temporary, index=False, compression="gzip")
        temporary.replace(path)
        if tracking is not None and capture_stats is not None:
            tracking.to_csv(track_temp,index=False,compression="gzip")
            track_temp.replace(track_path)
        with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn, conn:
            conn.execute("""
                INSERT INTO scans (scan_id,file_name,analyzed_time,original_count,removed_count,
                    total,normal,ddos,prediction_time,created_at,capture_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (scan_id, file_name, analyzed_time, original_count,
                  removed_count, total, normal, ddos, prediction_time,
                  datetime.now(timezone.utc).isoformat(), json.dumps(capture_stats) if capture_stats else None))
    except Exception:
        temporary.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        track_temp.unlink(missing_ok=True)
        track_path.unlink(missing_ok=True)
        raise
    return scan_id

def list_scans():
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn:
        return pd.read_sql_query(
            "SELECT * FROM scans ORDER BY created_at DESC", conn
        )

def load_scan(scan_id, features):
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM scans WHERE scan_id = ?", (scan_id,)
        ).fetchone()
    if row is None:
        raise ValueError("Scan no longer exists.")
    metadata = dict(row)
    results = pd.read_csv(
        result_path(scan_id), compression="gzip",
        dtype={c: "string" for c in ["Source IP", "Destination IP", "Timestamp", "End Timestamp", "Protocol"]},
        float_precision="round_trip",
    )
    required = {"Flow ID", "Prediction", "Confidence (%)", *features}
    if not required.issubset(results.columns):
        raise ValueError("Saved results do not match the required features.")
    total, normal, ddos, _ = statistics(results)
    if (total, normal, ddos) != (metadata["total"], metadata["normal"], metadata["ddos"]):
        raise ValueError("Saved results do not match the scan summary.")
    capture_stats = json.loads(metadata["capture_json"]) if metadata.get("capture_json") else None
    tracking = None
    if capture_stats is not None:
        tracking = pd.read_csv(tracking_path(scan_id),compression="gzip",
            dtype={c:"string" for c in ["Source IP","Destination IP","Timestamp","End Timestamp","Protocol"]})
        if len(tracking) != metadata["original_count"] or int(tracking["Prediction"].isin(["Normal","Attack"]).sum()) != total:
            raise ValueError("Saved tracking records do not match scan metadata.")
    return metadata, results, tracking, capture_stats

def delete_scan(scan_id):
    path = result_path(scan_id)
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn, conn:
        conn.execute("DELETE FROM scans WHERE scan_id = ?", (scan_id,))
    path.unlink(missing_ok=True)
    tracking_path(scan_id).unlink(missing_ok=True)


try:
    init_history()
    history_available = True
except (OSError, sqlite3.Error) as exc:
    history_available = False
    st.warning(f"Scan history storage is unavailable: {exc}")

# Session state is separate from persistent history.
defaults = {
    "page": "Dashboard", "file_id": None, "file_name": None,
    "dataset": None, "clean_data": None, "results": None,
    "prediction_time": None, "analyzed_time": None,
    "removed_count": 0, "original_count": 0,
    "upload_version": 0, "active_scan_id": None,
    "confirm_clear": False, "confirm_delete": None,
    "history_error": None, "tracking": None, "capture_stats": None, "history_saved_requested": False,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

navigation = [
    ("Dashboard", ":material/dashboard:"),
    ("Traffic Detection", ":material/security:"),
    ("Traffic Analytics", ":material/analytics:"),
    ("Traffic Tracking", ":material/route:"),
    ("Detection Records", ":material/table_chart:"),
    ("Reports", ":material/download:"),
    ("Scan History", ":material/history:"),
]
if st.session_state.page not in [name for name, _ in navigation]:
    st.session_state.page = "Dashboard"

def reset_current(page_name="Dashboard"):
    version = st.session_state.upload_version + 1
    for key, value in defaults.items():
        st.session_state[key] = value
    st.session_state.upload_version = version
    st.session_state.page = page_name

def change_page(page_name):
    st.session_state.page = page_name
    st.session_state.confirm_delete = None

with st.sidebar:
    brand_icon, brand_name = st.columns([1, 3.2], gap="small", vertical_alignment="center")
    with brand_icon:
        st.image(BRAND_LOGO, width=48)
    with brand_name:
        st.markdown("**Network**  \n**Monitoring Tool**")
    st.divider()
    for name, icon in navigation:
        st.button(
            name, icon=icon, key=f"nav_{name}",
            type="primary" if st.session_state.page == name else "secondary",
            use_container_width=True, on_click=change_page, args=(name,),
        )
    st.divider()
    if st.button("Clear Results", icon=":material/delete_outline:", use_container_width=True):
        st.session_state.confirm_clear = True
    if st.session_state.confirm_clear:
        st.warning("Clear current results? Saved scan history will remain.")
        c1, c2 = st.columns(2)
        if c1.button("Clear", key="confirm_clear_yes", type="primary"):
            reset_current()
            st.rerun()
        if c2.button("Cancel", key="confirm_clear_no"):
            st.session_state.confirm_clear = False
            st.rerun()

page = st.session_state.page
# Shared header: preserve the original dataset and analysis timestamp row.
header_text, header_art = st.columns([5, 1.2], gap="medium", vertical_alignment="center")
with header_text:
    st.title("Intelligent Network Traffic Monitoring")
    st.warning("Provisional Random Forest: trained on the supplied normal and attack capture sessions. No independent validation yet. Attack predictions are not confirmed DoS/DDoS incidents.")
    st.caption(
        "Monitor network activity, detect abnormal traffic and investigate potential security threats."
    )
with header_art:
    st.image(NETWORK_DIAGRAM, width=145)

c1, c2 = st.columns(2)
dataset_label = c1.empty()
time_label = c2.empty()

def update_header():
    dataset_label.caption(":material/database: Dataset: " + (st.session_state.file_name or "Not uploaded"))
    time_label.caption(":material/calendar_month: Analyzed: " + (st.session_state.analyzed_time or "Not analyzed yet"))

update_header()
st.divider()

def require_results():
    if st.session_state.results is None:
        st.info("Upload and analyze a dataset, or restore a previous scan from Scan History.")
        st.button("Go to Traffic Detection", on_click=change_page,
                  args=("Traffic Detection",), key=f"go_{page}")
        st.stop()
    if st.session_state.results.empty:
        st.warning("No flows were eligible for model classification. You can still investigate observed traffic.")
        st.button("Go to Traffic Tracking", on_click=change_page,args=("Traffic Tracking",),key=f"track_{page}")
        st.stop()
    return st.session_state.results


def show_summary(results):
    total, normal, ddos, rate = statistics(results)
    for col, label, value in zip(st.columns(4),
        ["Total Network Flows", "Normal Traffic", "Predicted Attack", "Anomaly Rate"],
        [f"{total:,}", f"{normal:,}", f"{ddos:,}", f"{rate:.2f}%" if total else "N/A"]):
        col.metric(label, value)

def show_alert(results):
    _, _, ddos, rate = statistics(results)
    if not len(results):
        st.warning("No flows were eligible for model prediction.")
    elif ddos:
        st.warning(f"Potential attack traffic predicted: {ddos:,} flows ({rate:.2f}%). Further investigation is recommended.")
    else:
        st.success("No Attack traffic was predicted by the current model.")

def show_charts(results):
    total, normal, ddos, _ = statistics(results)
    counts = pd.DataFrame({"Traffic Type": ["Normal", "Attack"], "Network Flows": [normal, ddos]})
    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Network Traffic Distribution")
        fig = px.pie(counts, names="Traffic Type", values="Network Flows",
                     color="Traffic Type", color_discrete_map=COLORS, hole=.65)
        fig.update_traces(textinfo="percent")
        fig.add_annotation(text=f"<b>{total:,}</b><br>Total Flows", x=.5, y=.5, showarrow=False)
        fig.update_layout(height=340, margin=dict(l=15,r=15,t=20,b=20),
                          legend=dict(orientation="h", y=-.12, x=.5, xanchor="center"))
        st.plotly_chart(fig, theme="streamlit", use_container_width=True)
    with c2, st.container(border=True):
        st.subheader("Normal vs Attack Traffic")
        fig = px.bar(counts, x="Traffic Type", y="Network Flows",
                     color="Traffic Type", color_discrete_map=COLORS, text="Network Flows")
        fig.update_traces(textposition="outside", texttemplate="%{text:,}")
        fig.update_layout(height=340, showlegend=False, margin=dict(l=15,r=15,t=30,b=20),
                          yaxis_range=[0, max(normal,ddos)*1.18], xaxis_title="Traffic Classification")
        st.plotly_chart(fig, theme="streamlit", use_container_width=True)

def processing_summary(results):
    elapsed = st.session_state.prediction_time
    if elapsed is None or results.empty:
        return
    with st.expander("Processing Summary"):
        c1,c2,c3 = st.columns(3)
        c1.metric("Prediction Time", f"{elapsed:.4f} s")
        c2.metric("Prediction Throughput", f"{len(results)/elapsed:,.2f} flows/s" if elapsed else "N/A")
        c3.metric("Average Time per Flow", f"{elapsed/len(results)*1000:.6f} ms")
        st.caption("Batch prediction only; excludes preprocessing, probability calculation and rendering.")

def export_csv(data):
    # Escape untrusted text in spreadsheet exports, not numeric feature values.
    safe = data.copy()
    for column in safe.select_dtypes(include=["object", "string"]).columns:
        safe[column] = safe[column].map(
            lambda v: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
        )
    return safe.to_csv(index=False).encode("utf-8")

def port_table_for(results):
    ports = results[["Destination Port", "Prediction"]].copy()
    ports["Destination Port"] = pd.to_numeric(ports["Destination Port"], errors="coerce")
    ports = ports[ports["Destination Port"].between(0,65535) & (ports["Destination Port"] % 1 == 0)]
    ports["Destination Port"] = ports["Destination Port"].astype(int).astype(str)
    table = pd.crosstab(ports["Destination Port"], ports["Prediction"]).reindex(columns=["Normal","Attack"], fill_value=0)
    table["Total Flows"] = table["Normal"] + table["Attack"]
    table["Attack Rate (%)"] = (100 * table["Attack"] / table["Total Flows"]).round(2)
    return table.sort_values("Total Flows", ascending=False).reset_index()

# 1. DASHBOARD
if page == "Dashboard":
    st.header("Dashboard")
    if st.session_state.results is None:
        for col,label in zip(st.columns(4), ["Total Network Flows","Normal Traffic","Predicted Attack","Anomaly Rate"]):
            col.metric(label, "—")
        st.info("Upload a network traffic dataset or restore a saved scan.")
        st.button("Go to Traffic Detection", type="primary", on_click=change_page, args=("Traffic Detection",))
    else:
        show_summary(st.session_state.results)
        show_alert(st.session_state.results)
        if not st.session_state.results.empty:
            show_charts(st.session_state.results)
        if st.session_state.capture_stats:
            capture=st.session_state.capture_stats
            st.caption(f"Capture: {capture['packets_total']:,} packets; {capture['flows_extracted']:,} tracked flows; "
                       f"{st.session_state.removed_count:,} tracking-only flows.")
            st.warning("PCAP model predictions are experimental. Normal is not proof of safe traffic.")
            if capture.get("used_for_training"):
                st.caption("This was a training capture, not an independent test.")
            st.button("View Traffic Tracking",on_click=change_page,args=("Traffic Tracking",),key="dashboard_track")
        st.caption("Results describe uploaded network flows; predictions are not confirmed incidents.")

# 2. TRAFFIC DETECTION
elif page == "Traffic Detection":
    st.header("Traffic Detection")
    st.caption("Upload network flow CSV files or offline PCAP/PCAPNG captures.")
    st.warning("Only upload captures and datasets you are authorized to analyze. On a public deployment, saved scan history is shared; use a private/local app for sensitive data.")
    st.caption("PCAP: model inference supports eligible IPv4 TCP flows only; other IP traffic remains available for tracking. 50 MiB, 200,000 packets and 30,000 flows maximum.")
    uploaded = st.file_uploader("Upload Network Traffic Dataset", type=["csv","pcap","pcapng"],
                                key=f"traffic_upload_{st.session_state.upload_version}")
    if uploaded is not None:
        data_bytes = uploaded.getvalue()
        suffix = Path(uploaded.name).suffix.lower()
        file_id = hashlib.sha256(uploaded.name.encode()+data_bytes).hexdigest()
        if st.session_state.file_id != file_id:
            for key in ["file_id","file_name","dataset","clean_data","results","prediction_time",
                        "analyzed_time","removed_count","original_count","active_scan_id","history_error","tracking","capture_stats","history_saved_requested"]:
                st.session_state[key] = defaults[key]
            update_header()
            try:
                with st.spinner("Validating dataset..."):
                    capture_stats = None
                    if suffix in (".pcap",".pcapng"):
                        if list(selected_features) != PCAP_FEATURES:
                            raise ValueError("PCAP extractor does not match the trained feature list.")
                        df, capture_stats = extract_pcap(data_bytes)
                        capture_stats["used_for_training"] = hashlib.sha256(data_bytes).hexdigest() in {
                            item["capture_sha256"] for item in model_profile["training_capture_checks"]}
                    elif suffix == ".csv":
                        df = pd.read_csv(io.BytesIO(data_bytes))
                    else:
                        raise ValueError("Unsupported file format.")
                    df.columns = df.columns.str.strip()
                    aliases = {"Src IP":"Source IP","Dst IP":"Destination IP",
                               "Src Port":"Source Port","Dst Port":"Destination Port"}
                    df = df.rename(columns={a:b for a,b in aliases.items() if a in df.columns and b not in df.columns})
                    if df.columns.duplicated().any():
                        raise ValueError("Duplicate column names after header cleanup.")
                    derived = prepare_model_features(df)
                    clean = derived.dropna().copy()
                    for feature in selected_features:
                        if feature not in df.columns or feature in PCAP_FEATURES[-3:]:
                            df[feature] = derived[feature]
                    if clean.empty and capture_stats is None:
                        raise ValueError("No valid network flows available.")
                    st.session_state.update(
                        file_id=file_id, file_name=uploaded.name, dataset=df, capture_stats=capture_stats,
                        clean_data=clean, original_count=len(df), removed_count=len(df)-len(clean)
                    )
                    update_header()
            except Exception as exc:
                st.error(f"Dataset validation failed: {exc}")
                st.stop()

    if st.session_state.dataset is not None:
        df = st.session_state.dataset
        clean = st.session_state.clean_data
        st.success("Dataset validated successfully.")
        c1,c2,c3 = st.columns(3)
        c1.metric("Original Flows", f"{len(df):,}")
        c2.metric("Valid Flows", f"{len(clean):,}")
        c3.metric("Tracking-only Flows" if st.session_state.capture_stats else "Removed Invalid Flows", f"{st.session_state.removed_count:,}")
        if st.session_state.capture_stats:
            cap = st.session_state.capture_stats
            if cap.get("used_for_training"):
                st.warning("This exact capture was used to train the model. Its predictions are a training-data demonstration, not an independent test.")
            c1,c2,c3=st.columns(3)
            c1.metric("Captured Packets",f"{cap['packets_total']:,}")
            c2.metric("Tracked IP Packets",f"{cap['packets_tracked']:,}")
            c3.metric("Skipped Packets",f"{cap['packets_skipped']:,}")
            st.warning("This PCAP uses the same feature extractor as training. Independent captures are still required. Tracking-only flows are excluded from classification, not labeled Normal.")
            if clean.empty:
                st.info("No flows qualify for classification. Start detection to save tracking-only results.")
            st.download_button("Download Extracted Flow CSV",data=export_csv(df),file_name="Extracted_Network_Flows.csv",mime="text/csv")
        if st.session_state.capture_stats is None:
            st.caption("CSV requires the new base features and consistent units/flag definitions. If protocol is absent, provide TCP-only data. Transfer to external CSV exporters is unvalidated.")
        with st.expander("Dataset Preview"):
            st.dataframe(df.head(10), hide_index=True, use_container_width=True)
        with st.expander("Selected Network Features"):
            st.dataframe(pd.DataFrame({"Network Feature": selected_features}), hide_index=True, use_container_width=True)
        with st.expander("Preprocessed Data Preview"):
            st.dataframe(clean.head(10), hide_index=True, use_container_width=True)
        contains_endpoints = st.session_state.capture_stats is not None or any(c in df for c in ["Source IP","Destination IP","Timestamp"])
        save_requested = st.checkbox("Save this scan to server history",value=not contains_endpoints,
            key=f"save_history_{st.session_state.file_id}",disabled=not history_available,
            help="Server history is shared among app visitors. Leave unchecked for sensitive network metadata.")
        if st.button("Start Traffic Detection", icon=":material/play_arrow:", type="primary"):
            for key in ["results","prediction_time","analyzed_time","active_scan_id","history_error","tracking"]:
                st.session_state[key] = defaults[key]
            update_header()
            failed = False
            with st.status("Traffic detection in progress...", expanded=True) as status:
                progress = st.progress(0)
                try:
                    st.write("Preparing validated network flows...")
                    progress.progress(15)
                    st.write("Analyzing network traffic...")
                    start = time.perf_counter()
                    predictions = model.predict(clean) if not clean.empty else np.array([],dtype=int)
                    elapsed = time.perf_counter() - start if not clean.empty else 0.0
                    progress.progress(50)
                    st.write("Calculating prediction confidence...")
                    probabilities = model.predict_proba(clean) if not clean.empty else np.empty((0,2))
                    progress.progress(75)
                    st.write("Preparing results...")
                    results = clean.copy()
                    results.insert(0, "Flow ID", clean.index+1)
                    results["Prediction"] = np.where(predictions == 0,"Normal","Attack")
                    results["Confidence (%)"] = (np.max(probabilities, axis=1)*100).round(2)
                    for column in ["Destination Port","Source IP","Source Port","Destination IP","Protocol","Timestamp","End Timestamp","Packet Count","Payload Bytes","Wire Bytes","SYN Packets","SYN-ACK Packets","RST Packets","Extraction Note"]:
                        if column in df.columns and column not in results.columns:
                            results[column] = df.loc[clean.index,column]
                    timestamp = datetime.now(MYT).strftime("%d %b %Y, %I:%M:%S %p MYT")
                    tracking = build_tracking(df,results) if st.session_state.capture_stats is not None else None
                    st.session_state.update(results=results, tracking=tracking, prediction_time=elapsed, analyzed_time=timestamp)
                    progress.progress(90)
                    st.session_state.history_saved_requested = save_requested
                    if history_available and save_requested:
                        st.write("Saving scan history...")
                        try:
                            st.session_state.active_scan_id = save_scan(
                                st.session_state.file_name,timestamp,len(df),
                                st.session_state.removed_count,results,elapsed,
                                st.session_state.tracking,st.session_state.capture_stats
                            )
                        except Exception as exc:
                            st.session_state.history_error = str(exc)
                    elif save_requested:
                        st.session_state.history_error = "Local scan history storage is unavailable."
                    progress.progress(100)
                    update_header()
                    status.update(label="Traffic detection completed!", state="complete", expanded=False)
                    st.toast("Traffic detection completed successfully!", icon=":material/check_circle:")
                except Exception as exc:
                    failed = True
                    st.error(f"Detection failed: {exc}")
                    status.update(label="Traffic detection failed", state="error", expanded=True)
            if failed:
                st.stop()
    elif st.session_state.results is not None:
        st.info("You are viewing a saved scan. Upload a new CSV, PCAP or PCAPNG to run another detection.")
    if st.session_state.results is not None:
        results = st.session_state.results
        st.success(f"Processing completed. {len(results):,} flows classified.")
        if st.session_state.capture_stats:
            st.caption(f"{st.session_state.removed_count:,} additional flows are available for tracking without a model verdict.")
            st.button("View Traffic Tracking",icon=":material/route:",type="primary",on_click=change_page,args=("Traffic Tracking",))
        if st.session_state.active_scan_id:
            st.caption("Saved to Scan History.")
        elif not st.session_state.history_saved_requested:
            st.caption("Not saved to shared history; results remain available in this session. Download reports before closing.")
        if st.session_state.history_error:
            st.warning("Results are available, but history saving failed: " + st.session_state.history_error)
            if history_available and st.button("Retry saving scan history"):
                try:
                    st.session_state.active_scan_id = save_scan(
                        st.session_state.file_name,st.session_state.analyzed_time,
                        st.session_state.original_count,st.session_state.removed_count,
                        results,st.session_state.prediction_time,
                        st.session_state.tracking,st.session_state.capture_stats
                    )
                    st.session_state.history_error = None
                    st.rerun()
                except Exception as exc:
                    st.error(f"Unable to save history: {exc}")
        st.button("View Traffic Analytics", icon=":material/arrow_forward:", type="primary",
                  on_click=change_page, args=("Traffic Analytics",))
        processing_summary(results)

# 3. TRAFFIC ANALYTICS
elif page == "Traffic Analytics":
    st.header("Traffic Analytics")
    results = require_results()
    tab1,tab2,tab3,tab4 = st.tabs(["Traffic Characteristics","Destination Ports","Confidence Analysis","Feature Correlation"])
    sample = results.sample(n=min(20000,len(results)), random_state=42)
    with tab1:
        c1,c2 = st.columns(2)
        feature = c1.selectbox("Select Network Feature", selected_features)
        chart = c2.selectbox("Visualization Type", ["Box Plot","Histogram","Median Comparison"])
        stats = results.groupby("Prediction")[feature].agg(["count","mean","median","std","min","max"]).reset_index()
        medians = stats.set_index("Prediction")["median"]
        c1,c2 = st.columns(2)
        for col,category in [(c1,"Normal"),(c2,"Attack")]:
            val = medians.get(category,np.nan)
            col.metric(f"{category} Traffic Median", f"{val:,.4f}" if pd.notna(val) else "N/A")
        if chart == "Box Plot":
            fig = px.box(sample,x="Prediction",y=feature,color="Prediction",color_discrete_map=COLORS,points=False)
        elif chart == "Histogram":
            fig = px.histogram(sample,x=feature,color="Prediction",color_discrete_map=COLORS,nbins=50,barmode="overlay",opacity=.65)
        else:
            fig = px.bar(stats,x="Prediction",y="median",color="Prediction",color_discrete_map=COLORS,text_auto=".4s")
        fig.update_layout(height=420,margin=dict(t=25))
        st.plotly_chart(fig,use_container_width=True)
        st.subheader("Descriptive Statistics")
        st.dataframe(stats.round(4),hide_index=True,use_container_width=True)
        st.caption("Box plots and histograms use up to 20,000 sampled flows; statistics use all valid flows. Per-flow rates are not aggregate network utilization.")
    with tab2:
        if "Destination Port" not in results:
            st.info("No destination port information is available.")
        else:
            port_table = port_table_for(results)
            c1,c2 = st.columns(2)
            port_filter = c1.selectbox("Traffic Type",["All Traffic","Normal","Attack"],key="ports_filter")
            top_n = c2.selectbox("Number of Ports",[5,10,15,20],index=1)
            sort_by = "Total Flows" if port_filter == "All Traffic" else port_filter
            top = port_table[port_table[sort_by]>0].sort_values(sort_by,ascending=False).head(top_n)
            if top.empty:
                st.info("No matching port records.")
            else:
                values = ["Normal","Attack"] if port_filter == "All Traffic" else [port_filter]
                long = top.melt(id_vars="Destination Port",value_vars=values,var_name="Prediction",value_name="Network Flows")
                fig = px.bar(long,x="Destination Port",y="Network Flows",color="Prediction",color_discrete_map=COLORS,barmode="stack",
                             category_orders={"Destination Port":top["Destination Port"].tolist()})
                fig.update_xaxes(type="category")
                st.plotly_chart(fig,use_container_width=True)
                st.dataframe(top,hide_index=True,use_container_width=True)
                st.caption("Attack rates use all valid flows for each displayed port. Port numbers alone do not establish the application or confirm an incident.")
    with tab3:
        threshold = st.slider("Low Confidence Threshold (%)",50,100,80)
        low = results[results["Confidence (%)"] < threshold]
        c1,c2,c3 = st.columns(3)
        c1.metric("Average Confidence",f"{results['Confidence (%)'].mean():.2f}%")
        c2.metric("Low Confidence Flows",f"{len(low):,}")
        c3.metric("Low Confidence Rate",f"{100*len(low)/len(results):.2f}%")
        fig = px.histogram(sample,x="Confidence (%)",color="Prediction",color_discrete_map=COLORS,nbins=30,barmode="overlay",opacity=.65)
        fig.add_vline(x=threshold,line_dash="dash",annotation_text="Threshold")
        st.plotly_chart(fig,use_container_width=True)
        with st.expander("Inspect Low Confidence Records"):
            st.dataframe(low[["Flow ID","Prediction","Confidence (%)"]].head(500),hide_index=True,use_container_width=True)
        st.caption("The histogram uses up to 20,000 sampled flows. Model confidence is not guaranteed correctness.")
    with tab4:
        category = st.selectbox("Traffic Classification",["All Traffic","Normal","Attack"],key="correlation_filter")
        data = results if category == "All Traffic" else results[results["Prediction"].eq(category)]
        if len(data)<2:
            st.info("Insufficient records for correlation analysis.")
        else:
            fig = px.imshow(data[selected_features].corr(),color_continuous_scale="RdBu_r",zmin=-1,zmax=1,aspect="auto")
            fig.update_layout(height=650)
            st.plotly_chart(fig,use_container_width=True)
            st.caption("Pearson correlation describes linear relationships, not causation.")

# 4. TRAFFIC TRACKING
elif page == "Traffic Tracking":
    if st.session_state.results is None:
        st.header("Traffic Tracking")
        st.info("Run detection on a capture or CSV, or restore a saved scan.")
        st.button("Go to Traffic Detection",on_click=change_page,args=("Traffic Detection",))
        st.stop()
    tracking = st.session_state.tracking
    if tracking is None:
        tracking = st.session_state.results
    render_tracking(tracking,st.session_state.capture_stats,export_csv)

# 5. DETECTION RECORDS
elif page == "Detection Records":
    st.header("Detection Records")
    results = require_results()
    c1,c2,c3 = st.columns(3)
    category = c1.selectbox("Traffic Classification",["All Traffic","Normal","Attack"])
    limit = c2.selectbox("Records to Display",[100,500,1000,5000])
    confidence = c3.slider("Minimum Confidence (%)",0,100,0)
    filtered = results[results["Confidence (%)"] >= confidence].copy()
    if category != "All Traffic":
        filtered = filtered[filtered["Prediction"].eq(category)]
    c1,c2 = st.columns(2)
    flow_id = c1.text_input("Search Flow ID")
    sort = c2.selectbox("Sort Records",["Original Flow Order","Highest Confidence","Lowest Confidence"])
    if flow_id.strip():
        filtered = filtered[filtered["Flow ID"].astype(str).eq(flow_id.strip())]
    if "Destination Port" in filtered:
        port = st.text_input("Filter Destination Port")
        if port.strip():
            if port.strip().isdigit() and 0 <= int(port) <= 65535:
                filtered = filtered[pd.to_numeric(filtered["Destination Port"],errors="coerce").eq(int(port))]
            else:
                st.warning("Enter a valid port number between 0 and 65535.")
    for column in ["Source IP","Destination IP"]:
        if column in filtered:
            value = st.text_input(f"Filter {column} Address")
            if value.strip():
                filtered = filtered[filtered[column].astype(str).str.strip().eq(value.strip())]
    filtered = filtered.sort_values("Flow ID" if sort=="Original Flow Order" else "Confidence (%)",
                                    ascending=sort!="Highest Confidence")
    st.metric("Matching Network Flows",f"{len(filtered):,}")
    priority = ["Flow ID","Prediction","Confidence (%)","Timestamp","Source IP","Source Port","Destination IP","Destination Port","Protocol"]
    order = [c for c in priority if c in filtered] + [c for c in filtered if c not in priority]
    filtered = filtered[order]
    shown = st.multiselect("Displayed Columns",order,default=order)
    if shown:
        st.dataframe(filtered[shown].head(limit),hide_index=True,use_container_width=True,height=480,
                     column_config={"Confidence (%)":st.column_config.NumberColumn(format="%.2f%%")})
        st.caption(f"Showing {min(limit,len(filtered)):,} of {len(filtered):,} matching flows.")
    st.download_button("Download Filtered Records",data=export_csv(filtered),file_name="Filtered_Detection_Results.csv",mime="text/csv")
    st.caption("Flow ID is the original dataset record number. Confidence is the model's estimated class probability.")

# 5. REPORTS
elif page == "Reports":
    st.header("Reports")
    results = st.session_state.results
    if results is None:
        require_results()
    total,normal,ddos,rate = statistics(results)
    elapsed = st.session_state.prediction_time or 0
    summary = pd.DataFrame({"Metric":["Dataset","Analyzed Time","Total Analyzed Flows","Normal Flows","Predicted Attack Flows","Anomaly Rate (%)","Removed Invalid Flows","Prediction Time (s)","Prediction Throughput (flows/s)","Average Time per Flow (ms)"],
                            "Value":[str(st.session_state.file_name),str(st.session_state.analyzed_time),str(total),str(normal),str(ddos),f"{rate:.4f}" if total else "N/A",str(st.session_state.removed_count),f"{elapsed:.6f}",f"{total/elapsed:.2f}" if elapsed else "N/A",f"{elapsed/total*1000:.6f}" if total else "N/A"]})
    capture=st.session_state.capture_stats
    if capture:
        summary=pd.concat([summary,pd.DataFrame({"Metric":["Capture Packets","Tracked IP Packets","Skipped Packets","Tracking-only Flows","Capture Start (MYT)","Capture End (MYT)","Truncated Packets","Out-of-order Packets"],
            "Value":[str(capture["packets_total"]),str(capture["packets_tracked"]),str(capture["packets_skipped"]),str(st.session_state.removed_count),capture["capture_start"],capture["capture_end"],str(capture["truncated_packets"]),str(capture["out_of_order_packets"])]})],ignore_index=True)
    st.subheader("Detection Report Summary")
    st.dataframe(summary,hide_index=True,use_container_width=True)
    stats = results.groupby("Prediction")[selected_features].agg(["mean","median","std","min","max"])
    stats.columns = [f"{feature}_{metric}" for feature,metric in stats.columns]
    reports = [
        ("Complete Detection Results",results,"Network_Traffic_Detection_Results.csv"),
        ("Suspicious Traffic Report",results[results["Prediction"].eq("Attack")],"Suspicious_Traffic_Report.csv"),
        ("Detection Summary",summary,"Network_Detection_Summary.csv"),
        ("Traffic Descriptive Statistics",stats.reset_index(),"Network_Traffic_Statistics.csv"),
    ]
    tracking = st.session_state.tracking if st.session_state.tracking is not None else results
    if st.session_state.tracking is not None:
        reports.append(("All Traffic Tracking Records",tracking,"Traffic_Tracking_Records.csv"))
    for column in ["Source IP","Destination IP"]:
        if column in tracking:
            reports.append((f"{column} Tracking Summary",endpoint_table(tracking,column),f"{column.replace(' ','_')}_Summary.csv"))
    if "Destination Port" in results:
        reports.append(("Destination Port Report",port_table_for(results),"Destination_Port_Report.csv"))
    for title,data,filename in reports:
        with st.container(border=True):
            c1,c2 = st.columns([3,2])
            c1.markdown(f"**{title}**")
            c2.download_button("Download CSV", data=export_csv(data),file_name=filename,mime="text/csv",key=f"report_{filename}",use_container_width=True)
    with st.expander("Monitoring Recommendations"):
        if ddos:
            st.markdown("- Review predicted abnormal flows.\n- Correlate results with firewall and IDS logs.\n- Confirm suspicious activity before mitigation.")
        elif not total:
            st.write("No model verdict is available. Inspect Traffic Tracking and obtain a compatible capture.")
        else:
            st.write("Continue monitoring and review unusual endpoint patterns. A Normal prediction is not proof of safety.")
    st.caption("Reports describe offline model predictions, not confirmed attack events. This provisional model has no independent validation.")
    if capture and capture.get("used_for_training"):
        st.warning("This report describes a training capture, not an independent evaluation.")

# 6. SCAN HISTORY
elif page == "Scan History":
    st.header("Scan History")
    st.caption("Review and restore completed scans from this provisional model. Older model history remains separate.")
    if not history_available:
        st.stop()
    try:
        history = list_scans()
    except Exception as exc:
        st.error(f"Unable to read scan history: {exc}")
        st.stop()

    c1,c2 = st.columns(2)
    c1.metric("Total Scans",f"{len(history):,}")
    c2.metric("Scans with Predicted Anomalies",f"{int(history['ddos'].gt(0).sum()):,}")
    if history.empty:
        st.info("No saved scans yet. Select the save-to-history checkbox during detection to retain a scan.")
        st.stop()

    c1,c2 = st.columns(2)
    search = c1.text_input("Search dataset name or scan ID")
    kind = c2.selectbox("Filter Scan History",["All Scans","With Predicted Attack","No Predicted Attack"])
    filtered = history.copy()
    if search.strip():
        query = search.strip()
        filtered = filtered[filtered["file_name"].str.contains(query,case=False,regex=False) |
                            filtered["scan_id"].str.contains(query,case=False,regex=False)]
    if kind == "With Predicted Attack":
        filtered = filtered[filtered["ddos"]>0]
    elif kind == "No Predicted Attack":
        filtered = filtered[filtered["ddos"]==0]
    if filtered.empty:
        st.info("No matching scans.")
        st.stop()

    view = filtered.assign(
        **{"Input Type":filtered["file_name"].map(lambda n:Path(n).suffix.upper().lstrip(".") or "CSV"),"Unclassified Flows":filtered["removed_count"]},
        **{"Scan ID": filtered["scan_id"].str[:12].str.upper(),
           "Anomaly Rate (%)": (100*filtered["ddos"]/filtered["total"].replace(0,np.nan)).round(2)}
    )
    view = view.rename(columns={"file_name":"Dataset","analyzed_time":"Analyzed Time",
                               "total":"Analyzed Flows","normal":"Normal","ddos":"Predicted Attack"})
    st.dataframe(view[["Scan ID","Dataset","Input Type","Analyzed Time","Analyzed Flows","Unclassified Flows","Normal","Predicted Attack","Anomaly Rate (%)"]],
                 hide_index=True,use_container_width=True)
    choices = filtered.set_index("scan_id").to_dict("index")
    selected = st.selectbox("Select a scan",list(choices),
                            format_func=lambda sid:f"{sid[:12].upper()} | {choices[sid]['file_name']} | {choices[sid]['analyzed_time']}")
    entry = choices[selected]
    c1,c2,c3 = st.columns(3)
    c1.metric("Analyzed Flows",f"{entry['total']:,}")
    c2.metric("Normal",f"{entry['normal']:,}")
    c3.metric("Predicted Attack",f"{entry['ddos']:,}")
    col1,col2 = st.columns(2)
    if col1.button("View Scan",type="primary",icon=":material/folder_open:",use_container_width=True):
        try:
            metadata, restored, tracking, capture_stats = load_scan(selected,selected_features)
            reset_current("Dashboard")
            st.session_state.update(
                results=restored, file_name=metadata["file_name"], tracking=tracking, capture_stats=capture_stats,
                analyzed_time=metadata["analyzed_time"], prediction_time=metadata["prediction_time"],
                original_count=metadata["original_count"],removed_count=metadata["removed_count"],
                active_scan_id=selected
            )
            st.rerun()
        except Exception as exc:
            st.error(f"Unable to restore scan: {exc}")

    if col2.button("Delete Scan",icon=":material/delete_outline:",use_container_width=True):
        st.session_state.confirm_delete = selected
    if st.session_state.confirm_delete == selected:
        st.warning(f"Permanently delete scan {selected[:12].upper()} and its saved records?")
        c1,c2 = st.columns(2)
        if c1.button("Confirm Delete",type="primary",key="delete_yes"):
            try:
                delete_scan(selected)
                if st.session_state.active_scan_id == selected:
                    reset_current("Scan History")
                st.session_state.confirm_delete = None
                st.rerun()
            except Exception as exc:
                st.error(f"Unable to delete scan: {exc}")
        if c2.button("Cancel",key="delete_no"):
            st.session_state.confirm_delete = None
            st.rerun()

    st.caption("History is stored on the server. Streamlit Cloud storage may reset and is shared by app visitors. Do not upload sensitive captures to a public app; use a private or local deployment. Clearing current results does not erase saved scans.")
