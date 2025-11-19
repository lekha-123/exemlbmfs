# train_mlbmfs_models.py
#
# Train real ML models for MLBMFS on Philly jobs:
#  - queue_model.pkl   : predicts queue level (0,1,2)
#  - quantum_model.pkl : predicts quantum_scale (0.4–2.0)
#
# Run:
#   (venv) python train_mlbmfs_models.py

import os
import json
import random
from datetime import datetime

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_squared_error
import joblib

# ======= CONFIG – EDIT PATH TO YOUR TRACE ROOT IF NEEDED =======
TRACE_ROOT = r"D:\Backup-May2025\Desktop\PHD\DC MEETING\MLBMFS\code\mlbmfs_philly_pipeline\philly_trace_extracted\trace-data"
MAX_JOBS = 10_000
QUEUE_MODEL_PATH = "mlbmfs_queue_model.pkl"
QUANTUM_MODEL_PATH = "mlbmfs_quantum_model.pkl"
# ===============================================================


def parse_ts(ts: str) -> float:
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()


def load_raw_jobs(trace_root: str, max_jobs: int):
    path = os.path.join(trace_root, "cluster_job_log.json")
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    parsed = []
    for idx, rec in enumerate(records):
        if len(parsed) >= max_jobs:
            break

        status = rec.get("status")
        if status not in ("Pass", "Failed", "Killed"):
            continue

        submitted_time = rec.get("submitted_time")
        attempts = rec.get("attempts") or []
        if not submitted_time or not attempts:
            continue

        last_attempt = attempts[-1]
        st = last_attempt.get("start_time")
        et = last_attempt.get("end_time")
        if not st or not et:
            continue

        try:
            sub_ts = parse_ts(submitted_time)
            st_ts = parse_ts(st)
            et_ts = parse_ts(et)
        except ValueError:
            continue

        dur_s = max(et_ts - st_ts, 0.0)
        if dur_s <= 0:
            continue

        # gpu count
        num_gpus = 0
        for d in last_attempt.get("detail") or []:
            num_gpus += len(d.get("gpus") or [])
        if num_gpus <= 0:
            num_gpus = 1

        user = rec.get("user", "tenant0")
        tenant_id = abs(hash(str(user))) % 64

        parsed.append({
            "job_id": idx,
            "tenant_id": tenant_id,
            "arrival_s": sub_ts,
            "dur_s": dur_s,
            "num_gpus": num_gpus,
        })

    return parsed


def build_training_data(jobs):
    # Normalize arrival to 0-based and build feature matrix
    min_arrival = min(j["arrival_s"] for j in jobs)
    for j in jobs:
        j["arrival_rel_ms"] = (j["arrival_s"] - min_arrival) * 1000.0
        j["est_ms"] = j["dur_s"] * 1000.0

    # Use duration quantiles to define queue labels: 0 (short),1 (medium),2 (long)
    durs = np.array([j["est_ms"] for j in jobs], dtype=float)
    q1, q3 = np.percentile(durs, [33, 66])

    X = []
    y_queue = []
    y_quantum = []

    rng = random.Random(0)
    for j in jobs:
        est = j["est_ms"]
        num_gpus = j["num_gpus"]
        tenant = j["tenant_id"]
        arrival = j["arrival_rel_ms"]

        # features (all numeric)
        features = [
            np.log10(est + 1.0),
            num_gpus,
            tenant,
            np.log10(arrival + 1.0),
        ]

        # queue label
        if est <= q1:
            q_lvl = 0
            q_scale = 0.6
        elif est <= q3:
            q_lvl = 1
            q_scale = 1.0
        else:
            q_lvl = 2
            q_scale = 1.4

        # Add a bit of noise to quantum scale so regressor learns a distribution
        q_scale *= rng.uniform(0.9, 1.1)
        q_scale = float(np.clip(q_scale, 0.4, 2.0))

        X.append(features)
        y_queue.append(q_lvl)
        y_quantum.append(q_scale)

    X = np.array(X, dtype=float)
    y_queue = np.array(y_queue, dtype=int)
    y_quantum = np.array(y_quantum, dtype=float)
    return X, y_queue, y_quantum


def main():
    print("[TRAIN] Loading jobs from Philly…")
    jobs = load_raw_jobs(TRACE_ROOT, MAX_JOBS)
    print(f"[TRAIN] Got {len(jobs)} jobs")

    X, y_queue, y_quantum = build_training_data(jobs)
    Xq_train, Xq_test, yq_train, yq_test = train_test_split(X, y_queue, test_size=0.2, random_state=42)
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y_quantum, test_size=0.2, random_state=42)

    # ---- Train queue classifier ----
    print("[TRAIN] Training queue classifier…")
    clf = GradientBoostingClassifier(random_state=0)
    clf.fit(Xq_train, yq_train)
    yq_pred = clf.predict(Xq_test)
    print("[TRAIN] Queue classifier report:")
    print(classification_report(yq_test, yq_pred))
    joblib.dump(clf, QUEUE_MODEL_PATH)
    print(f"[TRAIN] Saved queue model to {QUEUE_MODEL_PATH}")

    # ---- Train quantum regressor ----
    print("[TRAIN] Training quantum regressor…")
    reg = GradientBoostingRegressor(random_state=0)
    reg.fit(Xr_train, yr_train)
    yr_pred = reg.predict(Xr_test)
    mse = mean_squared_error(yr_test, yr_pred)
    print(f"[TRAIN] Quantum regressor MSE: {mse:.6f}")
    joblib.dump(reg, QUANTUM_MODEL_PATH)
    print(f"[TRAIN] Saved quantum model to {QUANTUM_MODEL_PATH}")


if __name__ == "__main__":
    main()
