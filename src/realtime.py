"""
Lightweight real-time packet monitor using the trained model.

Requires administrator privileges for packet capture and Npcap on Windows.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import pandas as pd
from colorama import Fore, Style, init as color_init
from scapy.all import IP, TCP, UDP, sniff  # type: ignore

from .config import ARTIFACT_DIR


@dataclass
class FlowStats:
    first_seen: float
    last_seen: float
    src_bytes: int = 0
    dst_bytes: int = 0
    src_packets: int = 0
    dst_packets: int = 0

    def duration(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    def total_packets(self) -> int:
        return self.src_packets + self.dst_packets


class FlowTracker:
    def __init__(self) -> None:
        self.flows: Dict[Tuple[str, str, int, int, str], FlowStats] = {}

    def update(self, pkt) -> Tuple[Tuple, FlowStats, bool]:
        now = time.time()
        proto = "tcp" if pkt.haslayer(TCP) else "udp" if pkt.haslayer(UDP) else "ip"
        sport = int(pkt.sport) if hasattr(pkt, "sport") else 0
        dport = int(pkt.dport) if hasattr(pkt, "dport") else 0
        key = (pkt[IP].src, pkt[IP].dst, sport, dport, proto)

        stats = self.flows.get(key)
        created = False
        if stats is None:
            stats = FlowStats(first_seen=now, last_seen=now)
            self.flows[key] = stats
            created = True
        else:
            stats.last_seen = now

        payload_len = len(pkt.payload)
        stats.src_bytes += payload_len
        stats.src_packets += 1
        return key, stats, created


def load_model():
    model = joblib.load(ARTIFACT_DIR / "model.joblib")
    with open(ARTIFACT_DIR / "feature_spec.json", "r", encoding="utf-8") as f:
        spec = json.load(f)
    return model, spec


def default_row(spec: dict) -> dict:
    row = {c: 0.0 for c in spec["numeric"]}
    row.update({c: "unknown" for c in spec["categorical"]})
    return row


def packet_to_row(pkt, stats: FlowStats, spec: dict) -> dict:
    row = default_row(spec)
    row["duration"] = stats.duration()
    row["src_bytes"] = stats.src_bytes
    row["dst_bytes"] = stats.dst_bytes
    row["count"] = stats.src_packets
    row["srv_count"] = stats.dst_packets

    if pkt.haslayer(TCP):
        row["protocol_type"] = "tcp"
        row["service"] = "tcp"
        flags = pkt.sprintf("%TCP.flags%")
        row["flag"] = flags or "SF"
    elif pkt.haslayer(UDP):
        row["protocol_type"] = "udp"
        row["service"] = "udp"
        row["flag"] = "SF"
    else:
        row["protocol_type"] = "ip"
        row["service"] = "other"
        row["flag"] = "SF"
    return row


def predict_batch(rows: List[dict], model, spec: dict) -> List[Tuple[int, float]]:
    df = pd.DataFrame(rows, columns=spec["categorical"] + spec["numeric"])
    preds = model.predict(df)
    probas = model.predict_proba(df)[:, 1] if hasattr(model, "predict_proba") else [0.0] * len(preds)
    return list(zip(preds, probas))


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-time NIDS monitor")
    parser.add_argument("--iface", required=True, help="Interface to sniff (e.g., Wi-Fi, eth0)")
    parser.add_argument("--batch-size", type=int, default=10, help="Predict every N packets")
    parser.add_argument("--alert-threshold", type=float, default=0.6, help="Probability threshold for alerting")
    args = parser.parse_args()

    color_init(autoreset=True)
    model, spec = load_model()
    tracker = FlowTracker()

    buffer_rows: List[dict] = []
    buffer_keys: List[Tuple] = []

    def handle_packet(pkt) -> None:
        if not pkt.haslayer(IP):
            return
        key, stats, _ = tracker.update(pkt)
        row = packet_to_row(pkt, stats, spec)
        buffer_rows.append(row)
        buffer_keys.append(key)

        if len(buffer_rows) >= args.batch_size:
            results = predict_batch(buffer_rows, model, spec)
            for (pred, proba), flow_key in zip(results, buffer_keys):
                src, dst, sport, dport, proto = flow_key
                if pred == 1 and proba >= args.alert_threshold:
                    print(
                        f"{Fore.RED}[ALERT]{Style.RESET_ALL} {proto.upper()} {src}:{sport} -> {dst}:{dport} "
                        f"prob={proba:.2f}"
                    )
            buffer_rows.clear()
            buffer_keys.clear()

    print(f"[start] sniffing on {args.iface}. Ctrl+C to stop.")
    try:
        sniff(iface=args.iface, prn=handle_packet, store=False)
    except PermissionError:
        print("Permission denied. Run as Administrator/root and ensure Npcap is installed.")
    except KeyboardInterrupt:
        print("\n[stop] exiting")


if __name__ == "__main__":
    main()

