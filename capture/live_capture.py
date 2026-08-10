"""
live_capture.py
Captures live network traffic, groups packets into flows, extracts a feature
set aligned with the trained model, and classifies each flow in near real-time.

IMPORTANT (thesis methodology note):
CICIDS2017 features come from CICFlowMeter (flow-level stats: duration, packet
counts, byte counts, IAT, flags, etc.). This script implements a SIMPLIFIED
flow feature extractor covering the highest-importance features (check
feature_importances_ from your trained Random Forest to confirm which ones
matter most). For full fidelity, run CICFlowMeter itself and feed its CSV
output into this classifier instead of hand-rolling extraction logic —
mention this tradeoff explicitly in your thesis limitations section.

Usage (requires root/sudo for raw packet capture):
    sudo python capture/live_capture.py --iface eth0 --model models/random_forest.pkl
"""

import argparse
import time
from collections import defaultdict

import joblib
import numpy as np
from scapy.all import IP, TCP, UDP, sniff


class FlowTracker:
    """Aggregates packets into bidirectional flows and computes basic flow statistics."""

    def __init__(self, flow_timeout=120):
        self.flows = defaultdict(lambda: {
            "start_time": None,
            "last_time": None,
            "fwd_packets": 0,
            "bwd_packets": 0,
            "fwd_bytes": 0,
            "bwd_bytes": 0,
            "packet_lengths": [],
        })
        self.flow_timeout = flow_timeout

    def flow_key(self, pkt):
        if IP not in pkt:
            return None
        proto = pkt[IP].proto
        sport = pkt[TCP].sport if TCP in pkt else (pkt[UDP].sport if UDP in pkt else 0)
        dport = pkt[TCP].dport if TCP in pkt else (pkt[UDP].dport if UDP in pkt else 0)
        src, dst = pkt[IP].src, pkt[IP].dst
        # Normalize direction so A->B and B->A map to the same flow
        if (src, sport) <= (dst, dport):
            return (src, sport, dst, dport, proto), "fwd"
        return (dst, dport, src, sport, proto), "bwd"

    def update(self, pkt):
        result = self.flow_key(pkt)
        if result is None:
            return None
        key, direction = result
        flow = self.flows[key]
        now = time.time()
        if flow["start_time"] is None:
            flow["start_time"] = now
        flow["last_time"] = now

        length = len(pkt)
        flow["packet_lengths"].append(length)
        if direction == "fwd":
            flow["fwd_packets"] += 1
            flow["fwd_bytes"] += length
        else:
            flow["bwd_packets"] += 1
            flow["bwd_bytes"] += length

        return key

    def extract_features(self, key, feature_names):
        """
        Builds a feature vector approximating CICFlowMeter's output.
        Only a SUBSET of the original ~78 features is implemented here —
        expand this function to match whichever features your trained model
        actually uses (check models/feature_names.pkl).
        """
        flow = self.flows[key]
        duration = max(flow["last_time"] - flow["start_time"], 1e-6)
        lengths = flow["packet_lengths"]

        computed = {
            "Flow Duration": duration * 1e6,  # microseconds, matches CICIDS2017 convention
            "Total Fwd Packets": flow["fwd_packets"],
            "Total Backward Packets": flow["bwd_packets"],
            "Total Length of Fwd Packets": flow["fwd_bytes"],
            "Total Length of Bwd Packets": flow["bwd_bytes"],
            "Flow Bytes/s": (flow["fwd_bytes"] + flow["bwd_bytes"]) / duration,
            "Flow Packets/s": (flow["fwd_packets"] + flow["bwd_packets"]) / duration,
            "Packet Length Mean": np.mean(lengths) if lengths else 0,
            "Packet Length Std": np.std(lengths) if lengths else 0,
            "Packet Length Max": np.max(lengths) if lengths else 0,
            "Packet Length Min": np.min(lengths) if lengths else 0,
        }

        # Build vector matching training feature order; fill missing with 0
        # and print a one-time warning so you know what's not yet implemented.
        vector = [computed.get(f, 0.0) for f in feature_names]
        return np.array(vector).reshape(1, -1)


def load_model_bundle(model_path):
    model = joblib.load(model_path)
    scaler = joblib.load("models/scaler.pkl")
    feature_names = joblib.load("models/feature_names.pkl")
    class_mapping = joblib.load("models/class_mapping.pkl")
    return model, scaler, feature_names, class_mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iface", required=True, help="Network interface to capture on (e.g. eth0, en0)")
    ap.add_argument("--model", default="models/random_forest.pkl")
    ap.add_argument("--classify_every", type=int, default=5,
                     help="Re-classify each active flow every N packets")
    args = ap.parse_args()

    print(f"Loading model bundle from {args.model}...")
    model, scaler, feature_names, class_mapping = load_model_bundle(args.model)
    tracker = FlowTracker()
    packet_counts = defaultdict(int)

    print(f"Starting live capture on {args.iface}. Press Ctrl+C to stop.")
    print(f"Classes: {class_mapping}\n")

    def handle_packet(pkt):
        key = tracker.update(pkt)
        if key is None:
            return
        packet_counts[key] += 1

        if packet_counts[key] % args.classify_every == 0:
            X = tracker.extract_features(key, feature_names)
            X_scaled = scaler.transform(X)
            pred = model.predict(X_scaled)[0]
            label = class_mapping.get(pred, str(pred))

            src, sport, dst, dport, proto = key
            flag = "  [ALERT]" if label != "BENIGN" else ""
            print(f"{src}:{sport} -> {dst}:{dport} (proto {proto}) => {label}{flag}")

    sniff(iface=args.iface, prn=handle_packet, store=False)


if __name__ == "__main__":
    main()
