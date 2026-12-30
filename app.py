import base64
import hashlib
import html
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
from traffic_tracking import build_tracking, endpoint_table, render_tracking
from model_registry import (DEFAULT_MODEL, SELECTABLE_MODELS, MODEL_NAMES, PREDICTION_NAMES, load_bundle, input_types,
                            prepare_upload, predicted_category)

st.set_page_config(
    page_title="ThreatLens | Intelligent Network Traffic Analyser",
    page_icon=":material/radar:",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "scan_history_rf_provisional.db"
RESULTS_DIR = BASE_DIR / "scan_results_rf_provisional"
COLORS = {"Normal": "#159956", "Attack": "#E04B4B", "Not classified": "#94A3B8"}
APP_VERSION = "2.7"
MYT = timezone(timedelta(hours=8))

# ThreatLens visual identity. The logo comes from the included local asset.
LOGO_PATH = BASE_DIR / "assets" / "threatlens_logo.png"
st.markdown("""
<style>
:root { --tl-blue:#2563EB; --tl-navy:#10243A; --tl-good:#159956; --tl-danger:#E04B4B; --tl-muted:#8191A6; }
.block-container {max-width:1440px; padding:2.3rem 2.6rem 2.5rem;}
[data-testid="stSidebar"] {border-right:1px solid color-mix(in srgb,currentColor 12%,transparent); min-width:245px;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap:.38rem;}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1rem;}
.st-key-tl_brand_home {width:100%;min-width:0;}
[data-testid="stSidebar"] .st-key-tl_brand_home button {
    display:flex !important;box-sizing:border-box !important;width:100% !important;max-width:100% !important;
    min-width:0 !important;min-height:94px !important;aspect-ratio:2.65/1;
    height:auto !important;align-items:center;justify-content:center;
    background-color:#fff !important;background-origin:content-box !important;
    background-position:center !important;background-repeat:no-repeat !important;background-size:contain !important;
    padding:15px 18px !important;border:1px solid rgba(16,36,58,.08) !important;
    border-radius:13px !important;box-shadow:0 1px 4px rgba(16,36,58,.10);
    color:transparent !important;cursor:pointer !important;overflow:hidden;
}
[data-testid="stSidebar"] .st-key-tl_brand_home button > * {opacity:0 !important;}
[data-testid="stSidebar"] .st-key-tl_brand_home button:hover {
    background-color:#fff !important;border-color:rgba(37,99,235,.5) !important;
    box-shadow:0 2px 8px rgba(37,99,235,.14);
}
[data-testid="stSidebar"] .st-key-tl_brand_home button:focus-visible {outline:3px solid #60a5fa;outline-offset:2px;}
.st-key-tl_summary {margin-bottom:1.05rem;}
.tl-overview-intro {padding:0 0 .65rem;}
.tl-overview-intro .tl-intro-lead {font-size:clamp(1.02rem,1.4vw,1.23rem);font-weight:600;line-height:1.4;margin:0 0 .65rem;color:inherit;opacity:.85;}
.tl-overview-intro .tl-intro-copy {font-size:1rem;line-height:1.7;text-align:justify;text-justify:inter-word;margin:0;}
@media (max-width:600px) {.tl-overview-intro .tl-intro-copy{text-align:left;}}
[data-testid="stSidebar"] button {min-height:41px; border-radius:7px; justify-content:flex-start; text-align:left; font-weight:550; transition:background .16s ease,border-color .16s ease;}
[data-testid="stSidebar"] button[kind="secondary"] {border-color:transparent;background:transparent;}
[data-testid="stSidebar"] button[kind="secondary"]:hover {background:color-mix(in srgb,#2563EB 11%,transparent);border-color:transparent;color:#2563EB;}
[data-testid="stSidebar"] button[kind="primary"] {background:#2563EB;border-color:#2563EB;color:#fff;}
[data-testid="stSidebar"] .st-key-tl_navigation button[kind="primary"] {background:rgba(37,99,235,.13);border-color:rgba(37,99,235,.18);color:#2563EB;}
[data-testid="stSidebar"] hr {margin:.8rem 0;}
.stButton button,.stDownloadButton button {border-radius:8px;min-height:39px;font-weight:550;transition:background .16s ease,border-color .16s ease;}
button[kind="primary"] {background:#2563EB;border-color:#2563EB;color:#fff;}
button:focus-visible {outline:3px solid #60a5fa;outline-offset:2px;}
[data-testid="stMetric"] {padding: .9rem 1rem; border:1px solid color-mix(in srgb,currentColor 12%,transparent); border-radius:12px; min-height:85px;}
[data-testid="stMetricLabel"] {font-size:.89rem;}
[data-testid="stMetricValue"] {font-size:1.65rem;letter-spacing:-.035em;font-weight:680;}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:13px;}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #8191a6;border-radius:12px;padding:1.7rem 1rem;}
[data-testid="stDataFrame"] {border-radius:10px;overflow:hidden;}
h1 {font-size:clamp(1.65rem,2.2vw,2.15rem)!important;letter-spacing:-.035em;font-weight:690!important;padding-top:0!important;}
h2 {font-size:1.25rem!important;letter-spacing:-.015em;font-weight:650!important;}
h3 {font-size:1.02rem!important;letter-spacing:-.01em;}
.tl-metric {position:relative;border:1px solid color-mix(in srgb,currentColor 13%,transparent);border-radius:12px;min-height:106px;padding:14px 15px;margin-bottom:.75rem;overflow:hidden;box-shadow:0 1px 2px rgba(0,0,0,.035);}
.tl-metric:before {content:"";position:absolute;inset:0 auto 0 0;width:3px;background:var(--accent);}
.tl-metric-label {font-size:.84rem;opacity:.78;font-weight:540;}
.tl-metric-value {font-variant-numeric:tabular-nums;font-size:clamp(1.35rem,2.4vw,2rem);font-weight:680;letter-spacing:-.045em;line-height:1.4;color:var(--accent);}
.tl-metric-note {font-size:.72rem;opacity:.7;line-height:1.4;}
@keyframes tl-reveal {from{opacity:.75;transform:translateY(3px)}to{opacity:1;transform:translateY(0)}}
@media (prefers-reduced-motion:no-preference) {
  .tl-metric,[data-testid="stPlotlyChart"] {animation:tl-reveal .2s ease-out;}
}
@media (max-width:800px) {.block-container{padding:1.8rem 1rem 1.5rem;} .tl-metric {min-height:91px;}}
</style>
""", unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def logo_bytes_as_text(path):
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")

def render_brand():
    """The accessible Streamlit button uses the existing logo as its image.
    Navigation stays in this session, so clicking it does not discard a scan."""
    if LOGO_PATH.is_file():
        encoded = logo_bytes_as_text(str(LOGO_PATH))
        st.markdown(
            '<style>[data-testid="stSidebar"] .st-key-tl_brand_home button {'
            f'background-image:url("data:image/png;base64,{encoded}") !important;'
            '}</style>',
            unsafe_allow_html=True,
        )
        with st.container(key="tl_brand_home"):
            st.button(
                "ThreatLens — return to Overview",
                key="nav_brand_home",
                use_container_width=True,
                on_click=change_page,
                args=("Overview",),
            )
    else:
        st.button("ThreatLens — return to Overview", key="nav_brand_home",
                  use_container_width=True, on_click=change_page, args=("Overview",))

# Cache only trusted bundled models, keyed by the selected pipeline.
@st.cache_resource
def load_model(model_key):
    return load_bundle(BASE_DIR, model_key)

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
        if "model_key" not in columns:
            # Existing history predates dual-model support and belongs to OSPF.
            conn.execute("ALTER TABLE scans ADD COLUMN model_key TEXT NOT NULL DEFAULT 'ospf'")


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
              results, prediction_time, tracking=None, capture_stats=None, model_key=DEFAULT_MODEL):
    if model_key not in MODEL_NAMES:
        raise ValueError("Unknown detection model.")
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
                    total,normal,ddos,prediction_time,created_at,capture_json,model_key)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (scan_id, file_name, analyzed_time, original_count,
                  removed_count, total, normal, ddos, prediction_time,
                  datetime.now(timezone.utc).isoformat(), json.dumps(capture_stats) if capture_stats else None, model_key))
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

def load_scan(scan_id):
    with closing(sqlite3.connect(DB_PATH, timeout=15)) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT * FROM scans WHERE scan_id = ?", (scan_id,)
        ).fetchone()
    if row is None:
        raise ValueError("Scan no longer exists.")
    metadata = dict(row)
    model_key = metadata.get("model_key") or DEFAULT_MODEL
    _, features, _ = load_model(model_key)
    results = pd.read_csv(
        result_path(scan_id), compression="gzip",
        dtype={c: "string" for c in ["Source IP", "Destination IP", "Timestamp", "End Timestamp", "Protocol"]},
        float_precision="round_trip",
    )
    required = {"Flow ID", "Prediction", "Confidence (%)", *features}
    if not required.issubset(results.columns):
        raise ValueError("Saved results do not match the required features.")
    # Normalize earlier saved scans to the current display names.
    results = results.drop(columns=["Detection Model"], errors="ignore")
    results["Selected Model"] = MODEL_NAMES[model_key]
    results["Predicted Category"] = np.where(results["Prediction"].eq("Normal"), "Normal", PREDICTION_NAMES[model_key])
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
    "page": "Overview", "file_id": None, "file_name": None, "model_key": DEFAULT_MODEL,
    "dataset": None, "clean_data": None, "results": None,
    "prediction_time": None, "analyzed_time": None,
    "removed_count": 0, "original_count": 0,
    "upload_version": 0, "active_scan_id": None,
    "confirm_clear": False, "confirm_delete": None,
    "history_error": None, "tracking": None, "capture_stats": None,
    "history_saved_requested": False, "scan_notice": None,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

navigation = [
    ("Overview", ":material/dashboard:"),
    ("Traffic Investigation", ":material/troubleshoot:"),
    ("Analytics", ":material/analytics:"),
    ("Reports", ":material/description:"),
    ("Scan History", ":material/history:"),
]
legacy_pages = {"Dashboard": "Overview", "Traffic Detection": "New Scan",
                "Traffic Analytics": "Analytics", "Traffic Tracking": "Traffic Investigation",
                "Detection Records": "Traffic Investigation"}
if st.session_state.page in legacy_pages:
    st.session_state.page = legacy_pages[st.session_state.page]
if st.session_state.page not in ["New Scan", *[name for name, _ in navigation]]:
    st.session_state.page = "Overview"

def reset_current(page_name="Overview", model_key=None):
    old_model_key = st.session_state.model_key
    version = st.session_state.upload_version + 1
    for key, value in defaults.items():
        st.session_state[key] = value
    st.session_state.upload_version = version
    st.session_state.page = page_name
    st.session_state.model_key = model_key if model_key is not None else old_model_key
    # Filters should not silently follow an old capture.
    for key in ["investigation_mode", "record_class", "record_flow_id", "record_sort",
                "record_port", "record_Source IP", "record_Destination IP",
                "tracking_status", "tracking_selected", "record_columns", "correlation_filter", "ports_filter"]:
        st.session_state.pop(key, None)

def change_page(page_name):
    st.session_state.page = page_name
    st.session_state.confirm_delete = None

def investigate(category="All Traffic", mode="Flow records"):
    st.session_state.investigation_mode = mode
    st.session_state.record_class = category
    st.session_state.page = "Traffic Investigation"

with st.sidebar:
    render_brand()
    st.button("New Scan", icon=":material/add_circle:", key="nav_New Scan",
              type="primary", use_container_width=True, on_click=change_page, args=("New Scan",))
    with st.container(key="tl_navigation"):
        for name, icon in navigation:
            st.button(name, icon=icon, key=f"nav_{name}",
                      type="primary" if st.session_state.page == name else "secondary",
                      use_container_width=True, on_click=change_page, args=(name,))
    if st.session_state.file_name is not None:
        st.divider()
        if st.button("Clear current scan", icon=":material/delete_outline:", use_container_width=True):
            st.session_state.confirm_clear = True
    if st.session_state.confirm_clear:
        st.warning("Clear the current scan? Saved history will remain.")
        c1, c2 = st.columns(2)
        if c1.button("Clear", key="confirm_clear_yes", type="primary"):
            reset_current()
            st.rerun()
        if c2.button("Cancel", key="confirm_clear_no"):
            st.session_state.confirm_clear = False
            st.rerun()

page = st.session_state.page
model_key = st.session_state.model_key
direct_ospf = model_key == "ospf_direct"
record_unit = "window" if direct_ospf else "flow"
record_units = record_unit + "s"
if page == "Overview":
    st.title("Intelligent Network Traffic Monitoring and Anomaly Detection")
    st.markdown(
        '<div class="tl-overview-intro">'
        '<p class="tl-intro-lead">Discover potential threats within your network traffic.</p>'
        '<p class="tl-intro-copy">ThreatLens enables users to analyse network traffic, identify suspicious activities '
        'and investigate potential security threats through intelligent traffic classification and interactive visual analytics.</p>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.divider()
    st.header("Overview")
else:
    st.title(page)

if page == "New Scan":
    choice = st.radio(
        "Selected Model", SELECTABLE_MODELS, format_func=MODEL_NAMES.get,
        index=SELECTABLE_MODELS.index(model_key) if model_key in SELECTABLE_MODELS else 0, horizontal=True,
        key=f"model_choice_{st.session_state.upload_version}",
        help="Choose one of the two independent Random Forest models."
    )
    if choice != model_key:
        reset_current("New Scan", model_key=choice)
        st.rerun()
    if model_key == "ddos":
        st.caption("Analyse network traffic for potential DDoS anomalies.")
    else:
        st.caption("Analyse IPv4 OSPFv2 routing messages in 10-second observation windows.")
        st.warning("Provisional lab model trained on two capture sessions; independent accuracy is not established. An anomaly does not identify a specific rogue router.")
elif st.session_state.results is not None and page != "Scan History":
    st.caption(f"Selected Model: {MODEL_NAMES[model_key]}")
    if direct_ospf:
        st.warning("Provisional OSPF window predictions are not independently validated and do not identify an attacker. Legitimate topology changes may be flagged.")
    if model_key == "ddos" and st.session_state.capture_stats is not None:
        st.caption("PCAP-based DDoS predictions are experimental; accuracy on raw captures has not been validated.")

try:
    model, selected_features, model_profile = load_model(model_key)
except Exception as exc:
    st.error(f"Unable to load {MODEL_NAMES[model_key]}: {exc}")
    if st.button("Return to OSPF Anomaly Detection", key="recover_model"):
        reset_current("New Scan", model_key=DEFAULT_MODEL)
        st.rerun()
    st.stop()
if st.session_state.scan_notice:
    st.toast(st.session_state.scan_notice, icon=":material/check_circle:")
    st.session_state.scan_notice = None

def require_results(allow_empty=False):
    if st.session_state.results is None:
        st.info("Run a new scan or open a saved scan to view this page.")
        st.button("Start a new scan", type="primary", on_click=change_page,
                  args=("New Scan",), key=f"go_{page}")
        st.stop()
    if st.session_state.results.empty and not allow_empty:
        st.warning(f"No {record_units} were eligible for model classification. You can still inspect the observed traffic.")
        st.button("View observed traffic", on_click=investigate,
                  args=("All Traffic", "Traffic tracking"), key=f"track_{page}")
        st.stop()
    return st.session_state.results

def metric_card(col, label, value, accent, note=""):
    # Labels and numbers are internally generated; escaping is still applied.
    with col:
        st.markdown(f'<div class="tl-metric" style="--accent:{accent}">'
                    f'<div class="tl-metric-label">{html.escape(label)}</div>'
                    f'<div class="tl-metric-value">{html.escape(value)}</div>'
                    f'<div class="tl-metric-note">{html.escape(note)}</div></div>', unsafe_allow_html=True)

def show_summary(results):
    total, normal, attack, rate = statistics(results)
    details = [
        (f"Analyzed {record_units}", f"{total:,}", "#2563EB", "Eligible model inputs"),
        ("Normal traffic", f"{normal:,}", "#159956", f"{100*normal/total:.2f}% of classified" if total else "No model verdict"),
        ("Predicted anomalies" if direct_ospf else "Predicted attacks", f"{attack:,}", "#E04B4B", f"Investigate suspicious {record_units}"),
        ("Anomaly rate", f"{rate:.2f}%" if total else "N/A", "#D97706", f"Of classified {record_units} only"),
    ]
    for col, args in zip(st.columns(4), details):
        metric_card(col, *args)

def show_alert(results):
    total, _, attack, rate = statistics(results)
    if not total:
        st.warning("No model verdict is available for this scan. Investigate the observed traffic instead.")
    elif attack:
        st.warning(f"Potential anomalous traffic: {attack:,} {record_units} ({rate:.2f}% of classified). Investigate before confirming an incident.", icon=":material/warning:")
    else:
        st.success(f"No anomalous {record_units} predicted. A Normal verdict does not prove safe traffic.", icon=":material/check_circle:")

def plot_chart(fig, key, height=305):
    fig.update_layout(height=height, margin=dict(l=8,r=12,t=15,b=12),
                      legend=dict(orientation="h",yanchor="top",y=-.13,x=0),
                      font=dict(size=12), hoverlabel=dict(namelength=-1))
    st.plotly_chart(fig, use_container_width=True, theme="streamlit", key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove":["lasso2d","select2d"]})

def observed_data():
    return st.session_state.tracking if st.session_state.tracking is not None else st.session_state.results

def show_charts(results):
    total, normal, attack, _ = statistics(results)
    c1, c2 = st.columns([1, 1.6], gap="medium")
    with c1, st.container(border=True):
        st.subheader("Traffic classification")
        if total:
            counts = pd.DataFrame({"Prediction": ["Normal", "Attack"], "Flows":[normal,attack]})
            fig = px.pie(counts, names="Prediction", values="Flows", color="Prediction",
                         color_discrete_map=COLORS, hole=.73)
            fig.update_traces(textinfo="none", sort=False, hovertemplate="%{label}: %{value:,} " + record_units + " (%{percent})<extra></extra>")
            fig.add_annotation(text=f"<b>{total:,}</b><br>Classified",x=.5,y=.5,showarrow=False,font=dict(size=17))
            plot_chart(fig,"overview_donut",height=258)
            st.caption(f"Only classified {record_units} are included in this distribution.")
        else:
            st.info(f"No eligible {record_units} were classified.")
    with c2, st.container(border=True):
        st.subheader("Window-start timeline" if direct_ospf else "Flow-start timeline")
        data = observed_data()
        if data is None or "Timestamp" not in data:
            st.info("No timestamps available in this file.")
            if total:
                st.caption(f"Normal: {normal:,} · Attack: {attack:,}")
        else:
            times = pd.to_datetime(data["Timestamp"],format="mixed",errors="coerce",
                                   dayfirst=not bool(st.session_state.capture_stats),utc=True)
            times = times.dt.tz_convert("Asia/Kuala_Lumpur")
            timed = data.assign(Time=times).dropna(subset=["Time"])
            if timed.empty:
                st.info("No parseable timestamps available.")
            else:
                sec = (timed["Time"].max()-timed["Time"].min()).total_seconds()
                step = "1s" if sec<=60 else "10s" if sec<=900 else "1min" if sec<=5400 else "5min" if sec<=27000 else f"{max(5,int(sec/90/60)+1)}min"
                timed["Time"] = timed["Time"].dt.floor(step)
                timeline = timed.groupby(["Time","Prediction"]).size().reset_index(name="Flows").sort_values("Time")
                fig = px.bar(timeline,x="Time",y="Flows",color="Prediction",color_discrete_map=COLORS,
                             category_orders={"Prediction":list(COLORS)},barmode="stack")
                fig.update_xaxes(title_text="Capture time (MYT)")
                fig.update_yaxes(title_text="Window starts" if direct_ospf else "Flow starts")
                plot_chart(fig,"overview_timeline",height=258)
                st.caption(f"{record_unit.title()} starts per {step}; not packet rate. Includes observed unclassified {record_units} when available.")
                if st.session_state.capture_stats is None:
                    st.caption("Naive CSV timestamps interpreted as UTC.")
                
def show_endpoints(results):
    if direct_ospf:
        if "Router IDs" in results and len(results):
            st.subheader("Observed OSPF routing activity")
            cols=[c for c in ["Timestamp","Router IDs","Router Source IPs","OSPF Packet Count","Hello Count","DBD Count","LS Request Count","LS Update Count","LS Ack Count","Prediction"] if c in results]
            st.dataframe(results[cols],hide_index=True,use_container_width=True)
            st.caption("Router identities are observed metadata only. The model classifies entire observation windows, not individual routers.")
        return
    suspects = results[results["Prediction"].eq("Attack")]
    if suspects.empty or not any(c in suspects for c in ["Source IP","Destination IP"]):
        return
    st.subheader("Endpoints to investigate")
    for col, field, title in zip(st.columns(2), ["Source IP","Destination IP"], ["Flow source IPs","Flow destination IPs"]):
        with col, st.container(border=True):
            st.markdown(f"**{title}**")
            if field not in suspects:
                st.caption("Not available in this capture.")
                continue
            top = suspects[field].dropna().astype(str).str.strip()
            top = top[top.ne("")].value_counts().head(5).rename_axis(field).reset_index(name="Predicted attack flows")
            if top.empty:
                st.caption("No valid endpoint addresses.")
            else:
                st.dataframe(top,hide_index=True,use_container_width=True,
                    column_config={"Predicted attack flows":st.column_config.ProgressColumn("Predicted attack flows",min_value=0,max_value=int(top["Predicted attack flows"].max()),format="%d")})

def show_capture_details():
    cap = st.session_state.capture_stats
    if cap:
        cols = st.columns(4)
        for col,label,value in zip(cols,["Captured packets",f"Observed {record_units}",f"Tracking-only {record_units}","Skipped packets"],
                                  [cap["packets_total"],cap["flows_extracted"],st.session_state.removed_count,cap["packets_skipped"]]):
            col.metric(label,f"{value:,}")
        if cap.get("used_for_training"):
            st.warning("This exact capture was used in training; results are a demonstration, not independent test performance.")
    else:
        st.caption(f"{st.session_state.removed_count:,} invalid or unsupported CSV rows excluded from inference.")

def save_current_scan():
    """Only an explicit click in Scan History writes a completed scan."""
    if not history_available or st.session_state.results is None or st.session_state.active_scan_id:
        return
    st.session_state.history_saved_requested = True
    try:
        st.session_state.active_scan_id = save_scan(
            st.session_state.file_name, st.session_state.analyzed_time,
            st.session_state.original_count, st.session_state.removed_count,
            st.session_state.results, st.session_state.prediction_time,
            st.session_state.tracking, st.session_state.capture_stats, st.session_state.model_key
        )
        st.session_state.history_error = None
        st.session_state.scan_notice = "Current scan saved"
    except Exception as exc:
        st.session_state.history_error = str(exc)

def processing_summary(results):
    elapsed = st.session_state.prediction_time
    if elapsed is None or results.empty:
        return
    with st.expander("Processing Summary"):
        c1,c2,c3 = st.columns(3)
        c1.metric("Prediction Time", f"{elapsed:.4f} s")
        c2.metric("Prediction Throughput", f"{len(results)/elapsed:,.2f} {record_units}/s" if elapsed else "N/A")
        c3.metric(f"Average Time per {record_unit.title()}", f"{elapsed/len(results)*1000:.6f} ms")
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

def render_detection_records():
    results = require_results(allow_empty=True)
    if results.empty:
        st.info(f"No classified {record_units}. Switch to Traffic tracking to inspect observed traffic.")
        return
    c1,c2,c3 = st.columns(3)
    category = c1.selectbox("Traffic Classification",["All Traffic","Normal","Attack"],key="record_class")
    limit = c2.selectbox("Records to Display",[100,500,1000,5000])
    confidence = c3.slider("Minimum Confidence (%)",0,100,0)
    filtered = results[results["Confidence (%)"] >= confidence].copy()
    if category != "All Traffic":
        filtered = filtered[filtered["Prediction"].eq(category)]
    c1,c2 = st.columns(2)
    flow_id = c1.text_input(f"Search {record_unit.title()} ID",key="record_flow_id")
    sort = c2.selectbox("Sort Records",["Original Flow Order","Highest Confidence","Lowest Confidence"],key="record_sort")
    if flow_id.strip():
        filtered = filtered[filtered["Flow ID"].astype(str).eq(flow_id.strip())]
    if "Destination Port" in filtered:
        port = st.text_input("Filter Destination Port",key="record_port")
        if port.strip():
            if port.strip().isdigit() and 0 <= int(port) <= 65535:
                filtered = filtered[pd.to_numeric(filtered["Destination Port"],errors="coerce").eq(int(port))]
            else:
                st.warning("Enter a valid port number between 0 and 65535.")
    address_cols = st.columns(2)
    for address_col,column in zip(address_cols,["Source IP","Destination IP"]):
        if column in filtered:
            value = address_col.text_input(f"Filter {column} Address",key=f"record_{column}")
            if value.strip():
                filtered = filtered[filtered[column].astype(str).str.strip().eq(value.strip())]
    filtered = filtered.sort_values("Flow ID" if sort=="Original Flow Order" else "Confidence (%)",
                                    ascending=sort!="Highest Confidence")
    st.metric(f"Matching {record_units.title()}",f"{len(filtered):,}")
    priority = ["Flow ID","Prediction","Predicted Category","Selected Model","Confidence (%)","Timestamp","End Timestamp","Router IDs","Router Source IPs","OSPF Area IDs","OSPF Packet Count","Unique Router Count","Source IP","Source Port","Destination IP","Destination Port","Protocol"]
    order = [c for c in priority if c in filtered] + [c for c in filtered if c not in priority]
    filtered = filtered[order]
    with st.expander("Displayed columns"):
        shown = st.multiselect("Choose columns",order,default=[c for c in priority if c in order],key="record_columns")
    if shown:
        st.dataframe(filtered[shown].head(limit),hide_index=True,use_container_width=True,height=480,
                     column_config={"Flow ID":st.column_config.NumberColumn(f"{record_unit.title()} ID"),"Confidence (%)":st.column_config.NumberColumn(format="%.2f%%")})
        st.caption(f"Showing {min(limit,len(filtered)):,} of {len(filtered):,} matching {record_units}.")
    st.download_button("Download filtered records",data=export_csv(filtered),file_name="Filtered_Detection_Results.csv",mime="text/csv")
    st.caption(f"{record_unit.title()} ID is the original dataset record number. Confidence is the model's estimated class probability, not validated certainty.")

# A single body placeholder replaces previous page content cleanly on automatic transitions.
page_content = st.empty()
with page_content.container():
    # 1. OVERVIEW
    if page == "Overview":
        if st.session_state.results is None:
            with st.container(border=True):
                st.subheader("Analyse network traffic")
                st.write("Select an anomaly detection model and upload a CSV, PCAP or PCAPNG file.")
                c1, c2, _ = st.columns([1,1,1])
                c1.button("Start new scan", type="primary", icon=":material/upload_file:", on_click=change_page,args=("New Scan",),use_container_width=True)
                c2.button("Open scan history", icon=":material/history:", on_click=change_page,args=("Scan History",),use_container_width=True)
            for col,args in zip(st.columns(4),[
                (f"Analyzed {record_units}","—","#2563EB","No scan loaded"),
                ("Normal traffic","—","#159956","No predictions"),
                ("Predicted anomalies" if direct_ospf else "Predicted attacks","—","#E04B4B","No predictions"),
                ("Anomaly rate","—","#D97706",f"Of classified {record_units}")]):
                metric_card(col,*args)
        else:
            results = st.session_state.results
            with st.container(key="tl_summary"):
                show_summary(results)
            show_alert(results)
            c1,c2,c3 = st.columns([1.2,1.2,1])
            c1.button(f"Investigate anomalous {record_units}",type="primary",icon=":material/troubleshoot:",on_click=investigate,args=("Attack",),use_container_width=True,disabled=not results["Prediction"].eq("Attack").any())
            c2.button("View observed traffic",icon=":material/route:",on_click=investigate,args=("All Traffic","Traffic tracking"),use_container_width=True)
            c3.button("Export reports",icon=":material/download:",on_click=change_page,args=("Reports",),use_container_width=True)
            show_charts(results)
            show_capture_details()
            show_endpoints(results)
            processing_summary(results)

    # 2. NEW SCAN
    elif page == "New Scan":
        uploaded = st.file_uploader("Upload Network Traffic Dataset", type=input_types(model_key),
                                    key=f"traffic_upload_{st.session_state.upload_version}")
        if uploaded is not None:
            data_bytes = uploaded.getvalue()
            suffix = Path(uploaded.name).suffix.lower()
            file_hash = hashlib.sha256()
            file_hash.update(model_key.encode())
            file_hash.update(uploaded.name.encode())
            file_hash.update(data_bytes)
            file_id = file_hash.hexdigest()
            if st.session_state.file_id != file_id:
                for key in ["file_id","file_name","dataset","clean_data","results","prediction_time",
                            "analyzed_time","removed_count","original_count","active_scan_id","history_error","tracking","capture_stats","history_saved_requested"]:
                    st.session_state[key] = defaults[key]
                for filter_key in ["record_class","record_flow_id","record_port","record_Source IP","record_Destination IP","record_columns","tracking_status"]:
                    st.session_state.pop(filter_key,None)
                try:
                    with st.spinner("Validating dataset..."):
                        df, clean, capture_stats = prepare_upload(data_bytes, suffix, model_key, model_profile)
                        if list(clean.columns) != list(selected_features):
                            raise ValueError("Extracted features do not match the selected model.")
                        st.session_state.update(
                            file_id=file_id, file_name=uploaded.name, dataset=df, capture_stats=capture_stats,
                            clean_data=clean, original_count=len(df), removed_count=len(df)-len(clean)
                        )
                except Exception as exc:
                    st.error(f"Dataset validation failed: {exc}")
                    st.stop()

        if st.session_state.dataset is not None:
            df = st.session_state.dataset
            clean = st.session_state.clean_data
            st.success("Dataset validated. Ready for analysis.", icon=":material/check_circle:")
            c1,c2,c3 = st.columns(3)
            c1.metric(f"Original {record_units.title()}", f"{len(df):,}")
            c2.metric(f"Valid {record_units.title()}", f"{len(clean):,}")
            c3.metric(f"Tracking-only {record_units.title()}" if st.session_state.capture_stats else f"Removed Invalid {record_units.title()}", f"{st.session_state.removed_count:,}")
            if st.session_state.capture_stats:
                cap = st.session_state.capture_stats
                if cap.get("used_for_training"):
                    st.warning("This exact capture was used to train the model. Its predictions are a training-data demonstration, not an independent test.")
                c1,c2,c3=st.columns(3)
                c1.metric("Captured Packets",f"{cap['packets_total']:,}")
                c2.metric("Parsed OSPF Packets" if direct_ospf else "Tracked IP Packets",f"{cap['packets_tracked']:,}")
                c3.metric("Skipped Packets",f"{cap['packets_skipped']:,}")
                if model_key == "ddos":
                    st.warning("PCAP-based DDoS predictions are experimental. The 15 CICIDS2017 features are reconstructed for eligible IPv4 TCP/UDP flows; accuracy on raw captures has not been validated.")
                elif direct_ospf:
                    st.caption("Direct OSPFv2 features include message counts, Hello/Dead intervals, neighbour changes, LSA sequence/body changes and Router-LSA base metrics. Partial or malformed windows do not receive a verdict.")
                else:
                    st.caption("Legacy OSPF-associated anomalies are inferred from IPv4 TCP flows.")
                if clean.empty:
                    st.info(f"No {record_units} qualify for classification. Analyse traffic to view tracking-only results.")
                st.download_button(f"Download Extracted {record_unit.title()} CSV",data=export_csv(df),file_name="Extracted_OSPF_Windows.csv" if direct_ospf else "Extracted_Network_Flows.csv",mime="text/csv")
            if st.session_state.capture_stats is None:
                if model_key == "ddos":
                    st.caption("Use the original CICIDS2017 feature definitions and units. Existing ground-truth Label columns are not used as inputs. A training-set CSV is a demonstration, not independent validation.")
                elif direct_ospf:
                    st.caption("CSV must contain the same 30 direct OSPF features from complete 10-second windows. Do not upload old TCP feature CSVs.")
                else:
                    st.caption("Legacy TCP CSV requires consistent OSPF-associated model feature units and flag definitions.")
            with st.expander("Dataset Preview"):
                st.dataframe(df.head(10), hide_index=True, use_container_width=True)
            with st.expander("Selected Network Features"):
                st.dataframe(pd.DataFrame({"Network Feature": selected_features}), hide_index=True, use_container_width=True)
            with st.expander("Preprocessed Data Preview"):
                st.dataframe(clean.head(10), hide_index=True, use_container_width=True)
            if st.button("Analyse traffic", icon=":material/play_arrow:", type="primary", use_container_width=True, key="run_detection"):
                for key in ["results","prediction_time","analyzed_time","active_scan_id","history_error","tracking"]:
                    st.session_state[key] = defaults[key]
                failed = False
                with st.status("Traffic detection in progress...", expanded=True) as status:
                    progress = st.progress(0)
                    try:
                        st.write(f"Preparing validated network {record_units}...")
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
                        results["Predicted Category"] = predicted_category(predictions, model_key)
                        results["Selected Model"] = MODEL_NAMES[model_key]
                        results["Confidence (%)"] = (np.max(probabilities, axis=1)*100).round(2)
                        for column in ["Destination Port","Source IP","Source Port","Destination IP","Protocol","Timestamp","End Timestamp","Packet Count","Payload Bytes","Wire Bytes","SYN Packets","SYN-ACK Packets","RST Packets","Extraction Note","Router IDs","Router Source IPs","OSPF Area IDs","Destination IPs","Complete Window"]:
                            if column in df.columns and column not in results.columns:
                                results[column] = df.loc[clean.index,column]
                        timestamp = datetime.now(MYT).strftime("%d %b %Y, %I:%M:%S %p MYT")
                        if st.session_state.capture_stats is not None and direct_ospf:
                            tracking = df.copy()
                            tracking.insert(0,"Flow ID",tracking.index+1)
                            tracking["Prediction"] = tracking["Flow ID"].map(results.set_index("Flow ID")["Prediction"]).fillna("Not classified")
                            tracking["Confidence (%)"] = tracking["Flow ID"].map(results.set_index("Flow ID")["Confidence (%)"])
                        else:
                            tracking = build_tracking(df,results) if st.session_state.capture_stats is not None else None
                        st.session_state.update(results=results, tracking=tracking, prediction_time=elapsed, analyzed_time=timestamp)
                        progress.progress(90)
                        st.session_state.history_saved_requested = False
                        progress.progress(100)
                        status.update(label="Traffic detection completed!", state="complete", expanded=False)
                    except Exception as exc:
                        failed = True
                        st.error(f"Detection failed: {exc}")
                        status.update(label="Traffic detection failed", state="error", expanded=True)
                if failed:
                    st.stop()
                st.session_state.scan_notice = f"Analysis complete · {len(results):,} classified {record_units}"
                change_page("Overview")
                page_content.empty()
                st.rerun()
        elif st.session_state.results is not None:
            st.info("You are viewing a saved scan. Upload a compatible dataset to run another detection.")
        if st.session_state.results is not None:
            results = st.session_state.results
            st.success(f"Processing completed. {len(results):,} {record_units} classified.")
            if st.session_state.capture_stats:
                st.caption(f"{st.session_state.removed_count:,} additional {record_units} are available for tracking without a model verdict.")
                st.button("View Traffic Tracking",icon=":material/route:",type="primary",on_click=investigate,args=("All Traffic","Traffic tracking"))
            st.button("View Analytics", icon=":material/arrow_forward:", type="primary",
                      on_click=change_page, args=("Analytics",))
            processing_summary(results)

        if st.session_state.results is not None or st.session_state.dataset is not None:
            if st.button("Choose a different file",key="choose_other"):
                reset_current("New Scan")
                st.rerun()

    # 3. TRAFFIC ANALYTICS
    elif page == "Analytics":
        results = require_results()
        tab1,tab2,tab3,tab4,tab5 = st.tabs(["OSPF features" if direct_ospf else "Flow features","OSPF message types" if direct_ospf else "Destination ports","Confidence","Correlation","Feature importance"])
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
            st.caption(f"Box plots and histograms use up to 20,000 sampled {record_units}; statistics use all valid {record_units}.")
        with tab2:
            if direct_ospf:
                message_cols=["Hello Count","DBD Count","LS Request Count","LS Update Count","LS Ack Count"]
                message_totals=results.groupby("Prediction")[message_cols].sum().reset_index().melt(id_vars="Prediction",var_name="Message Type",value_name="Packet Count")
                fig=px.bar(message_totals,x="Message Type",y="Packet Count",color="Prediction",color_discrete_map=COLORS,barmode="group")
                st.plotly_chart(fig,use_container_width=True)
                st.caption("Counts of decoded OSPF messages in classified observation windows, not individual attacker packets.")
                changes=["LSA Sequence Changes","LSA Body Changes","Same Sequence Body Changes","Router LSA Metric Changes","Hello Interval Changes","Dead Interval Changes","Hello Neighbor Set Changes"]
                st.subheader("Observed control-plane changes")
                st.dataframe(results[[c for c in ["Timestamp","Router IDs",*changes,"Prediction"] if c in results]],hide_index=True,use_container_width=True)
                st.caption("Changes are measured against earlier observations within the same capture. Legitimate convergence and topology changes can also change these fields.")
            elif "Destination Port" not in results:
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
            c2.metric(f"Low Confidence {record_units.title()}",f"{len(low):,}")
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

        with tab5:
            st.subheader("Random Forest feature importance")
            importance = pd.DataFrame({"Feature":selected_features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=True)
            fig = px.bar(importance,x="Importance",y="Feature",orientation="h",color_discrete_sequence=["#2563EB"])
            plot_chart(fig,"analytics_importance",height=520)
            st.caption("Impurity-based feature importance describes this fitted model, not causation or an explanation for an individual verdict.")

    # 4. TRAFFIC INVESTIGATION
    elif page == "Traffic Investigation":
        require_results(allow_empty=True)
        mode = st.radio("Investigation view", ["Flow records","Traffic tracking"],format_func=lambda v: "Window records" if direct_ospf and v=="Flow records" else v,horizontal=True,
                        key="investigation_mode",label_visibility="collapsed")
        if mode == "Flow records":
            render_detection_records()
        elif direct_ospf:
            data=observed_data()
            st.subheader("Observed OSPF windows")
            st.caption("Each row is a 10-second observation window. Router IDs are observed participants; a window verdict is not a router verdict.")
            cols=[c for c in ["Flow ID","Timestamp","End Timestamp","Router IDs","Router Source IPs","OSPF Area IDs","Destination IPs","Packet Count","Prediction","Confidence (%)","Extraction Note"] if c in data]
            st.dataframe(data[cols],hide_index=True,use_container_width=True,column_config={"Flow ID":st.column_config.NumberColumn("Window ID")})
            st.download_button("Download OSPF tracking CSV",data=export_csv(data),file_name="OSPF_Window_Tracking.csv",mime="text/csv")
        else:
            render_tracking(observed_data(),st.session_state.capture_stats,export_csv)

    # 5. REPORTS
    elif page == "Reports":
        results = st.session_state.results
        if results is None:
            require_results()
        total,normal,ddos,rate = statistics(results)
        elapsed = st.session_state.prediction_time or 0
        summary = pd.DataFrame({"Metric":["Selected Model","Dataset","Analyzed Time","Total Analyzed Flows","Normal Flows","Predicted Attack Flows","Anomaly Rate (%)","Removed Invalid Flows","Prediction Time (s)","Prediction Throughput (flows/s)","Average Time per Flow (ms)"],
                                "Value":[MODEL_NAMES[model_key],str(st.session_state.file_name),str(st.session_state.analyzed_time),str(total),str(normal),str(ddos),f"{rate:.4f}" if total else "N/A",str(st.session_state.removed_count),f"{elapsed:.6f}",f"{total/elapsed:.2f}" if elapsed else "N/A",f"{elapsed/total*1000:.6f}" if total else "N/A"]})
        capture=st.session_state.capture_stats
        if capture and model_key == "ddos":
            summary=pd.concat([summary,pd.DataFrame({"Metric":["Raw Capture Validation"],"Value":["Experimental CICIDS-style feature reconstruction; detection accuracy unvalidated on raw captures"]})],ignore_index=True)
        if capture:
            summary=pd.concat([summary,pd.DataFrame({"Metric":["Capture Packets","Tracked IP Packets","Skipped Packets","Tracking-only Flows","Capture Start (MYT)","Capture End (MYT)","Truncated Packets","Out-of-order Packets"],
                "Value":[str(capture["packets_total"]),str(capture["packets_tracked"]),str(capture["packets_skipped"]),str(st.session_state.removed_count),capture["capture_start"],capture["capture_end"],str(capture["truncated_packets"]),str(capture["out_of_order_packets"])]})],ignore_index=True)
        if direct_ospf:
            summary["Metric"]=summary["Metric"].str.replace("Flows","Windows",regex=False).str.replace("Flow","Window",regex=False).str.replace("flows/s","windows/s",regex=False).str.replace("Predicted Attack","Predicted Anomaly",regex=False)
            summary=pd.concat([summary,pd.DataFrame({"Metric":["Model validation","Analysis unit"],"Value":["Provisional; independent accuracy not established; no attacker attribution","10-second OSPF observation window"]})],ignore_index=True)
        st.subheader("Scan summary")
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
                st.markdown(f"- Review predicted abnormal {record_units}.\n- Correlate results with firewall and IDS logs.\n- Confirm suspicious activity before mitigation.")
            elif not total:
                st.write("No model verdict is available. Inspect Traffic Tracking and obtain a compatible capture.")
            else:
                st.write("Continue monitoring and review unusual endpoint patterns. A Normal prediction is not proof of safety.")
        if capture and capture.get("used_for_training"):
            st.warning("This report describes a training capture, not an independent evaluation.")

    # 6. SCAN HISTORY
    elif page == "Scan History":
        if not history_available:
            st.stop()
        if st.session_state.results is not None and not st.session_state.active_scan_id:
            st.button("Save current scan to shared history", type="primary", icon=":material/save:",
                      key="save_current_scan", on_click=save_current_scan,
                      help="This saves results and endpoint metadata on the shared server. Other app visitors may access it; do not save sensitive data.")
        if st.session_state.history_error:
            st.error(f"Unable to save scan: {st.session_state.history_error}")
        try:
            history = list_scans()
        except Exception as exc:
            st.error(f"Unable to read scan history: {exc}")
            st.stop()

        c1,c2 = st.columns(2)
        c1.metric("Total Scans",f"{len(history):,}")
        c2.metric("Scans with Predicted Anomalies",f"{int(history['ddos'].gt(0).sum()):,}")
        if history.empty:
            st.info("No saved scans yet. Complete a scan, then use Save current scan to shared history here.")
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
            **{"Input Type":filtered["file_name"].map(lambda n:Path(n).suffix.upper().lstrip(".") or "CSV"),"Selected Model":filtered["model_key"].map(MODEL_NAMES).fillna("Unknown model"),"Unclassified Records":filtered["removed_count"]},
            **{"Scan ID": filtered["scan_id"].str[:12].str.upper(),
               "Anomaly Rate (%)": (100*filtered["ddos"]/filtered["total"].replace(0,np.nan)).round(2)}
        )
        view = view.rename(columns={"file_name":"Dataset","analyzed_time":"Analyzed Time",
                                   "total":"Analyzed Records","normal":"Normal","ddos":"Predicted Attack"})
        st.dataframe(view[["Scan ID","Dataset","Selected Model","Input Type","Analyzed Time","Analyzed Records","Unclassified Records","Normal","Predicted Attack","Anomaly Rate (%)"]],
                     hide_index=True,use_container_width=True)
        choices = filtered.set_index("scan_id").to_dict("index")
        selected = st.selectbox("Select a scan",list(choices),
                                format_func=lambda sid:f"{sid[:12].upper()} | {choices[sid]['file_name']} | {choices[sid]['analyzed_time']}")
        entry = choices[selected]
        c1,c2,c3 = st.columns(3)
        c1.metric("Analyzed Records",f"{entry['total']:,}")
        c2.metric("Normal",f"{entry['normal']:,}")
        c3.metric("Predicted Attack",f"{entry['ddos']:,}")
        col1,col2 = st.columns(2)
        if col1.button("View Scan",type="primary",icon=":material/folder_open:",use_container_width=True):
            try:
                metadata, restored, tracking, capture_stats = load_scan(selected)
                reset_current("Overview", model_key=metadata.get("model_key") or DEFAULT_MODEL)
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

        st.caption("Clearing your current scan does not erase saved records.")
