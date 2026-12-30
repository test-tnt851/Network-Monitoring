"""Independent, versioned model contracts for ThreatLens.

The OSPF and CICIDS2017 models have separate feature definitions.
Raw DDoS captures use the experimental CICIDS-style reconstruction.
"""
from pathlib import Path
import json
import io
import hashlib
import joblib
import numpy as np
import pandas as pd
from pcap_processor import (
    FEATURES as PCAP_FEATURES, CICIDS_FEATURES, MAX_CAPTURE_BYTES,
    extract_pcap, prepare_model_features,
)

DEFAULT_MODEL = "ospf"
MODEL_NAMES = {"ospf": "OSPF Anomaly Detection", "ddos": "DDoS Anomaly Detection"}
PREDICTION_NAMES = {"ospf": "OSPF Anomaly", "ddos": "DDoS Anomaly"}
MODEL_FILES = {
    "ospf": ("Final_Random_Forest_Model.pkl", "Selected_Network_Features.pkl", "Model_Profile.json"),
    "ddos": ("DDoS_Random_Forest_Model.pkl", "DDoS_Selected_Network_Features.pkl", "DDoS_Model_Profile.json")
}

def input_types(key):
    return ["csv", "pcap", "pcapng"]

def load_bundle(base_dir, key):
    base = Path(base_dir)
    model_file, features_file, profile_file = MODEL_FILES[key]
    model = joblib.load(base / model_file)
    features = list(joblib.load(base / features_file))
    profile = json.loads((base / profile_file).read_text(encoding="utf-8"))
    expected = CICIDS_FEATURES if key == "ddos" else PCAP_FEATURES
    if list(model.classes_) != [0,1]:
        raise ValueError("Expected model labels 0 and 1.")
    if model.n_features_in_ != len(features) or list(model.feature_names_in_) != features:
        raise ValueError("Model and selected feature names or order do not match.")
    if features != expected or profile.get("features") != features:
        raise ValueError("The model, feature list and profile must match the selected pipeline.")
    return model, features, profile

def prepare_cicids_features(df):
    """Require actual CICIDS-compatible columns/units; never impute missing features."""
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after header cleanup.")
    missing = [f for f in CICIDS_FEATURES if f not in df.columns]
    if missing:
        raise ValueError("Missing CICIDS2017 features: " + ", ".join(missing))
    x = df[CICIDS_FEATURES].apply(pd.to_numeric, errors="coerce")
    return x.replace([np.inf, -np.inf],np.nan).dropna().copy()

def predicted_category(predictions, model_key):
    return np.where(np.asarray(predictions) == 0,"Normal",PREDICTION_NAMES[model_key])

def prepare_upload(data_bytes, suffix, model_key, model_profile):
    """Validate an upload and return raw/tracking flows, model input, capture info."""
    if len(data_bytes) > MAX_CAPTURE_BYTES:
        raise ValueError("The file exceeds the 200 MB upload limit.")
    if model_key not in MODEL_NAMES:
        raise ValueError("Unknown selected model.")
    capture_stats = None
    if suffix in (".pcap", ".pcapng"):
        df, capture_stats = extract_pcap(data_bytes, model_key=model_key)
        capture_stats["used_for_training"] = hashlib.sha256(data_bytes).hexdigest() in {
            item["capture_sha256"] for item in model_profile.get("training_capture_checks", [])
        }
    elif suffix == ".csv":
        df = pd.read_csv(io.BytesIO(data_bytes))
    else:
        raise ValueError("Unsupported file format.")
    df.columns = df.columns.str.strip()
    aliases = {"Src IP":"Source IP", "Dst IP":"Destination IP",
               "Src Port":"Source Port", "Dst Port":"Destination Port"}
    df = df.rename(columns={a:b for a,b in aliases.items() if a in df.columns and b not in df.columns})
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names after header cleanup.")
    if model_key == "ddos":
        clean = prepare_cicids_features(df)
    else:
        derived = prepare_model_features(df)
        clean = derived.dropna().copy()
        for feature in PCAP_FEATURES:
            if feature not in df.columns or feature in PCAP_FEATURES[-3:]:
                df[feature] = derived[feature]
    if clean.empty and capture_stats is None:
        raise ValueError("No valid network flows available.")
    return df, clean, capture_stats
