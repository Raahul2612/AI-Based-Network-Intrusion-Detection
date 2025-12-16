# AI-Based Network Intrusion Detection System

End-to-end example that downloads the NSL-KDD dataset, preprocesses it, trains a baseline Random Forest classifier, and runs a lightweight real-time packet monitor that reuses the trained model.

## Quickstart

```bash
# 1) Create env (optional)
python -m venv .venv
.venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Download & preprocess NSL-KDD
python -m src.data_prep

# 4) Train model
python -m src.train

# 5) Run live detector (admin privileges likely required)
python -m src.realtime --iface Wi-Fi
```

## Project Layout

- `src/data_prep.py` – downloads NSL-KDD, cleans columns, builds preprocessing pipeline, saves artifacts.
- `src/train.py` – trains a Random Forest using the saved pipeline; writes model + metrics.
- `src/realtime.py` – captures packets via Scapy, extracts simple flow features, runs the trained model, prints alerts.
- `requirements.txt` – Python dependencies.
- `artifacts/` – generated during preprocessing/training (`preprocessor.joblib`, `model.joblib`, `label_map.json`, metrics).
- `data/` – raw and processed datasets (created automatically).

## Notes & Limitations

- The real-time module extracts a minimal feature set (protocol, packet sizes, TCP flags, simple per-flow aggregates) and feeds it through the same preprocessing pipeline. Because NSL-KDD was generated from connection-level summaries, feature mismatch can reduce real-world accuracy. Treat this as a reference implementation; tune feature engineering and retrain with traffic closer to your environment (e.g., CIC-IDS2017).
- Packet capture generally requires administrator/root privileges. On Windows, run the terminal as Administrator and ensure Npcap is installed for Scapy.
- No datasets are bundled; scripts download the NSL-KDD train/test splits from GitHub mirrors. Large datasets may take time and bandwidth.
- The baseline model is intentionally simple; experiment with gradient boosting or shallow neural nets for better performance.