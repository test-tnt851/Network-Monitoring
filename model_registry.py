"""Independent, versioned model contracts for ThreatLens.

Do not pass the OSPF PCAP extractor's output to the CICIDS2017 model:
the packet and flow feature definitions are different.
"""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from pcap_processor import extract_pcap, prepare_model_features, FEATURES as PCAP_FEATURES

CICIDS_FEATURES = [
    "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Flow Bytes/s", "Flow Packets/s", "Packet Length Mean", "Packet Length Std",
    "Max Packet Length", "Min Packet Length", "Flow IAT Mean", "Flow IAT Std",
    "Fwd Packet Length Mean", "Bwd Packet Length Mean",
]
DEFAULT_MODEL = "ospf"
MODEL_NAMES = {"ospf": "OSPF route-hijacking anomaly detection",
               "ddos": "DDoS detection (CICIDS2017)"}
PREDICTION_NAMES = {"ospf": "OSPF-associated anomaly", "ddos": "Predicted DDoS"}
MODEL_FILES = {
    "ospf": ("Final_Random_Forest_Model.pkl", "Selected_Network_Features.pkl", "Model_Profile.json"),
    "ddos": ("DDoS_Random_Forest_Model.pkl", "DDoS_Selected_Network_Features.pkl", "DDoS_Model_Profile.json")
}

def input_types(key):
    return ["csv"] if key == "ddos" else ["pcap", "pcapng", "csv"]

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
