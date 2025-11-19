"""
mlbmfs_qos_philly.py

End-to-end simulation on Philly trace:
- Load jobs from: philly_trace_extracted/trace-data/cluster_job_log.json
- Run schedulers: FIFO, RR, StaticPriority, MLBMFS, MLBMFS-DA
- Compute QoS metrics
- Plot comparison graphs for all schedulers

Requirements:
  pip install numpy matplotlib
"""
import csv   # add this
...
OUT_JOBS_CSV = "philly_mlbmfs_inputs.csv" 
PLOTS_OUT_DIR = r"D:\Backup-May2025\Desktop\PHD\DC MEETING\MLBMFS\code\mlbmfs_philly_pipeline\plots"
  # add near TRACE_ROOT / MAX_JOBS_SUBSET

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple, Any
import json
import os
import random
import copy
import joblib

import numpy as np
import matplotlib.pyplot as plt

# ========= EDIT THIS FOR YOUR SETUP =========
TRACE_ROOT = r"D:\Backup-May2025\Desktop\PHD\DC MEETING\MLBMFS\code\mlbmfs_philly_pipeline\philly_trace_extracted\trace-data"
MAX_JOBS_SUBSET = 2000
TOTAL_GPUS = 16
# ===========================================


# =========================
# Job Model
# =========================

@dataclass
class Job:
    job_id: int
    tenant_id: int
    arrival_time: float  # ms (relative, simulation time)
    estimated_compute_ms: float
    num_gpus: int
    qos_deadline_s: Optional[float] = None
    priority_class: int = 0  # higher = more important

    # Runtime state
    remaining_time: float = field(init=False)
    start_time: Optional[float] = field(default=None)
    completion_time: Optional[float] = field(default=None)
    total_run_time: float = field(default=0.0)
    wait_time: float = field(default=0.0)
    current_queue_level: int = field(default=0)
    quantum_scale: float = field(default=1.0)

    def __post_init__(self):
        self.remaining_time = float(self.estimated_compute_ms)
    
def export_jobs_to_csv(jobs: List[Job], path: str):
    """
    Export the *preprocessed* Philly jobs used by the simulator.

    Columns:
      - job_id           : original index in cluster_job_log.json
      - tenant_id        : hashed user id (vc/user)
      - arrival_ms       : submitted_time normalized to start at 0 (ms)
      - compute_ms       : runtime of last attempt (end_time - start_time, ms)
      - num_gpus         : number of GPUs in last attempt
      - qos_deadline_s   : synthetic QoS deadline used for QoS evaluation
    """
    fieldnames = [
        "job_id",
        "tenant_id",
        "arrival_ms",
        "compute_ms",
        "num_gpus",
        "qos_deadline_s",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for j in jobs:
            writer.writerow({
                "job_id": j.job_id,
                "tenant_id": j.tenant_id,
                "arrival_ms": f"{j.arrival_time:.3f}",
                "compute_ms": f"{j.estimated_compute_ms:.3f}",
                "num_gpus": j.num_gpus,
                "qos_deadline_s": (
                    "" if j.qos_deadline_s is None else f"{j.qos_deadline_s:.3f}"
                ),
            })
    print(f"[EXPORT] Wrote {len(jobs)} preprocessed jobs to {path}")


# =========================
# Philly Loader
# =========================

def _first(rec: dict, keys: List[str], default=None):
    for k in keys:
        if k in rec and rec[k] is not None:
            return rec[k]
    return default


from datetime import datetime

def _parse_ts(ts: str) -> float:
    # Philly timestamps like "2017-10-07 01:12:09"
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()


def load_jobs_from_philly(trace_root: str, max_jobs: int = 10_000) -> List[Job]:
    """
    Loads jobs from cluster_job_log.json with schema:

      {
        "status": "Pass",
        "vc": "ee9e8c",
        "jobid": "...",
        "attempts": [
          {
            "start_time": "YYYY-MM-DD HH:MM:SS",
            "end_time":   "YYYY-MM-DD HH:MM:SS",
            "detail": [
              {"ip": "m47", "gpus": ["gpu0", "gpu1", ...]}
            ]
          },
          ...
        ],
        "submitted_time": "YYYY-MM-DD HH:MM:SS",
        "user": "ce2f4c"
      }

    We use:
      - submitted_time  → arrival
      - last attempt    → runtime + GPU count
      - user            → tenant
    """

    path = os.path.join(trace_root, "cluster_job_log.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"cluster_job_log.json not found at: {path}")

    # This file is a JSON array in the public Philly dump
    with open(path, "r", encoding="utf-8") as f:
        records = json.load(f)

    parsed = []

    for idx, rec in enumerate(records):
        if len(parsed) >= max_jobs:
            break

        status = rec.get("status")
        # Optionally only keep successful jobs
        if status not in ("Pass", "Failed", "Killed"):
            continue

        submitted_time = rec.get("submitted_time")
        attempts = rec.get("attempts") or []
        if not submitted_time or not attempts:
            continue

        # Use the *last* attempt as the final successful run
        last_attempt = attempts[-1]
        start_time = last_attempt.get("start_time")
        end_time = last_attempt.get("end_time")
        if not start_time or not end_time:
            continue

        try:
            sub_ts = _parse_ts(submitted_time)
            st_ts = _parse_ts(start_time)
            et_ts = _parse_ts(end_time)
        except ValueError:
            continue

        dur_s = max(et_ts - st_ts, 0.0)
        if dur_s <= 0:
            continue

        # GPU count: sum of gpus across all IPs in the last attempt
        num_gpus = 0
        for d in last_attempt.get("detail") or []:
            g_list = d.get("gpus") or []
            num_gpus += len(g_list)
        if num_gpus <= 0:
            num_gpus = 1

        user = rec.get("user", "tenant0")
        tenant_id = abs(hash(str(user))) % 64

        # no explicit priority in this log → 0
        priority_class = 0

        parsed.append((idx, sub_ts, dur_s, num_gpus, tenant_id, priority_class))

    if not parsed:
        raise RuntimeError("No jobs could be parsed from cluster_job_log.json (check schema / time format).")

    min_arrival_s = min(p[1] for p in parsed)

    jobs: List[Job] = []
    rng = random.Random(42)

    for job_id, arrival_s, dur_s, num_gpus, tenant_id, priority_class in parsed:
        arrival_rel_ms = (arrival_s - min_arrival_s) * 1000.0
        est_ms = dur_s * 10.0

        # Synthetic QoS deadline (only label, not synthetic job)
        qos_deadline_s = None
        if rng.random() < 0.3:
            qos_deadline_s = (est_ms / 1000.0) * rng.uniform(1.5, 3.0)

        jobs.append(
            Job(
                job_id=job_id,
                tenant_id=tenant_id,
                arrival_time=arrival_rel_ms,
                estimated_compute_ms=est_ms,
                num_gpus=max(1, num_gpus),
                qos_deadline_s=qos_deadline_s,
                priority_class=priority_class,
            )
        )

    print(f"[LOAD] Parsed {len(jobs)} jobs from Philly trace (subset of {len(records)} records)")
    return jobs


# =========================
# Jain Fairness
# =========================

def jain_fairness(values: List[float]) -> float:
    if not values:
        return 1.0
    x = np.array(values, dtype=float)
    if np.allclose(x, 0):
        return 1.0
    num = (x.sum() ** 2)
    den = len(x) * (x ** 2).sum()
    if den == 0:
        return 1.0
    return float(num / den)


# =========================
# ML Model Stub
# =========================
class SimpleMLModel:
    """
    Wrapper around trained sklearn models:

      - queue_model   : predicts queue level (0,1,2)
      - quantum_model : predicts quantum_scale (0.4–2.0)

    If PKL files are missing, falls back to a simple rule so code still runs.
    """

    def __init__(self, num_levels: int):
        self.num_levels = num_levels
        self.queue_model = None
        self.quantum_model = None

        try:
            self.queue_model = joblib.load("mlbmfs_queue_model.pkl")
            self.quantum_model = joblib.load("mlbmfs_quantum_model.pkl")
            print("[MLBMFS] Loaded trained ML models.")
        except Exception as e:
            print(f"[MLBMFS] WARNING: could not load trained models, using fallback rules. ({e})")

    # ----- feature builder used for both arrival + feedback -----
    def _build_features(self, job: Job, time_now: float) -> np.ndarray:
        est = job.estimated_compute_ms
        num_gpus = job.num_gpus
        tenant = job.tenant_id
        arrival = job.arrival_time
        return np.array(
            [np.log10(est + 1.0),
             num_gpus,
             tenant,
             np.log10(arrival + 1.0)],
            dtype=float
        ).reshape(1, -1)

    # ----- Initial queue placement -----
    def predict_initial_queue(self, job: Job, cluster_state: Dict[str, Any]) -> Tuple[int, float]:
        X = self._build_features(job, time_now=job.arrival_time)

        if self.queue_model is not None and self.quantum_model is not None:
            q_lvl = int(self.queue_model.predict(X)[0])
            q_scale = float(self.quantum_model.predict(X)[0])
            q_scale = float(np.clip(q_scale, 0.6, 1.2))   # SAFE RANGE

        else:
            # simple fallback if models missing
            est = job.estimated_compute_ms
            if est < 5_000:
                q_lvl, q_scale = 0, 0.6
            elif est < 60_000:
                q_lvl, q_scale = 1, 1.0
            else:
                q_lvl, q_scale = min(self.num_levels - 1, 2), 1.4

        q_lvl = max(0, min(self.num_levels - 1, q_lvl))
        q_scale = float(np.clip(q_scale, 0.6, 1.2))
        return q_lvl, q_scale

    # ----- Feedback-based queue update -----
    def predict_next_queue(
        self,
        job: Job,
        time_now: float,
        slowdown: float,
        deadline_slack: Optional[float],
        tenant_slowdown: float,
        gpu_util: float,
    ) -> Tuple[int, float]:

        X = self._build_features(job, time_now=time_now)

        if self.queue_model is not None and self.quantum_model is not None:
            q_lvl = int(self.queue_model.predict(X)[0])
            q_scale = float(self.quantum_model.predict(X)[0])
            q_scale = float(np.clip(q_scale, 0.6, 1.2))   # SAFE RANGE

        else:
            # reuse same rule as arrival as fallback
            est = job.estimated_compute_ms
            if est < 5_000:
                q_lvl, q_scale = 0, 0.6
            elif est < 60_000:
                q_lvl, q_scale = 1, 1.0
            else:
                q_lvl, q_scale = min(self.num_levels - 1, 2), 1.4

        # small nudges based on QoS feedback (still ML at core)
                # more aggressive boost for jobs that are too slow → reduces latency
        if slowdown > 3.0:
            q_lvl = max(0, q_lvl - 1)
        if slowdown > 6.0:
            q_lvl = max(0, q_lvl - 2)

        if deadline_slack is not None and deadline_slack < 10.0:
            q_lvl = max(0, q_lvl - 1)


        q_lvl = max(0, min(self.num_levels - 1, q_lvl))
        q_scale = float(np.clip(q_scale, 0.6, 1.8))
        return q_lvl, q_scale

    # ----- PCIe penalty for DA variant (unchanged heuristic, uses real ML outputs) -----
    def pcie_penalty(
        self,
        job: Job,
        pcie_group_loads: Dict[int, float],
        job_group: int
    ) -> float:
        load = pcie_group_loads.get(job_group, 0.0)
        return float(0.3*load)


# =========================
# Scheduler Base
# =========================

class SchedulerBase:
    def __init__(self, name: str, total_gpus: int):
        self.name = name
        self.total_gpus = total_gpus

    def run(self, jobs: List[Job]) -> List[Job]:
        raise NotImplementedError


# =========================
# FIFO Scheduler
# =========================

class FIFOScheduler(SchedulerBase):
    def run(self, jobs: List[Job]) -> List[Job]:
        time = 0.0
        jobs_sorted = sorted(jobs, key=lambda j: j.arrival_time)
        ready: List[Job] = []
        idx = 0

        while any(j.completion_time is None for j in jobs):
            while idx < len(jobs_sorted) and jobs_sorted[idx].arrival_time <= time:
                ready.append(jobs_sorted[idx])
                idx += 1

            if not ready:
                if idx < len(jobs_sorted):
                    time = jobs_sorted[idx].arrival_time
                    continue
                else:
                    break

            job = ready.pop(0)
            if job.start_time is None:
                job.start_time = time

            run_time = job.remaining_time
            time += run_time
            job.total_run_time += run_time
            job.remaining_time = 0.0
            job.completion_time = time
            job.wait_time = job.completion_time - job.arrival_time - job.total_run_time

        return jobs


# =========================
# Round Robin Scheduler
# =========================

class RRScheduler(SchedulerBase):
    def __init__(self, name: str, total_gpus: int, quantum_ms: float = 10_000.0):
        super().__init__(name, total_gpus)
        self.quantum_ms = quantum_ms

    def run(self, jobs: List[Job]) -> List[Job]:
        time = 0.0
        jobs_sorted = sorted(jobs, key=lambda j: j.arrival_time)
        ready: List[Job] = []
        idx = 0

        while any(j.completion_time is None for j in jobs):
            while idx < len(jobs_sorted) and jobs_sorted[idx].arrival_time <= time:
                ready.append(jobs_sorted[idx])
                idx += 1

            if not ready:
                if idx < len(jobs_sorted):
                    time = jobs_sorted[idx].arrival_time
                    continue
                else:
                    break

            job = ready.pop(0)
            if job.start_time is None:
                job.start_time = time

            run_time = min(self.quantum_ms, job.remaining_time)
            time += run_time
            job.total_run_time += run_time
            job.remaining_time -= run_time

            if job.remaining_time <= 0:
                job.completion_time = time
                job.wait_time = job.completion_time - job.arrival_time - job.total_run_time
            else:
                ready.append(job)

        return jobs


# =========================
# Static Priority Scheduler
# =========================

class StaticPriorityScheduler(SchedulerBase):
    def run(self, jobs: List[Job]) -> List[Job]:
        time = 0.0
        jobs_sorted = sorted(jobs, key=lambda j: j.arrival_time)
        ready: List[Job] = []
        idx = 0

        while any(j.completion_time is None for j in jobs):
            while idx < len(jobs_sorted) and jobs_sorted[idx].arrival_time <= time:
                ready.append(jobs_sorted[idx])
                idx += 1

            if not ready:
                if idx < len(jobs_sorted):
                    time = jobs_sorted[idx].arrival_time
                    continue
                else:
                    break

            ready.sort(key=lambda j: (-j.priority_class, j.arrival_time))
            job = ready.pop(0)

            if job.start_time is None:
                job.start_time = time

            run_time = job.remaining_time
            time += run_time
            job.total_run_time += run_time
            job.remaining_time = 0.0
            job.completion_time = time
            job.wait_time = job.completion_time - job.arrival_time - job.total_run_time

        return jobs


# =========================
# MLBMFS Scheduler
# =========================
class MLBMFSScheduler(SchedulerBase):
    def __init__(self, name: str, total_gpus: int, num_levels: int = 3):
        super().__init__(name, total_gpus)
        self.num_levels = num_levels
        self.base_quanta = [3_000.0, 8_000.0, 20_000.0]  # ms
        self.ml_model = SimpleMLModel(num_levels)

    def run(self, jobs: List[Job]) -> List[Job]:
        time = 0.0
        jobs_sorted = sorted(jobs, key=lambda j: j.arrival_time)
        queues: List[List[Job]] = [[] for _ in range(self.num_levels)]
        idx = 0
        tenant_stats: Dict[int, List[float]] = {}

        def handle_arrivals(t: float):
            nonlocal idx
            while idx < len(jobs_sorted) and jobs_sorted[idx].arrival_time <= t:
                j = jobs_sorted[idx]
                cluster_state: Dict[str, Any] = {}
                lvl, qscale = self.ml_model.predict_initial_queue(j, cluster_state)
                lvl = max(0, min(self.num_levels - 1, int(lvl)))
                j.current_queue_level = lvl
                j.quantum_scale = qscale
                queues[lvl].append(j)
                idx += 1

        def current_gpu_util() -> float:
            unfinished = sum(1 for j in jobs if j.completion_time is None)
            return unfinished / max(len(jobs), 1)

        handle_arrivals(time)

        while any(j.completion_time is None for j in jobs):
            if all(len(q) == 0 for q in queues):
                if idx < len(jobs_sorted):
                    time = jobs_sorted[idx].arrival_time
                    handle_arrivals(time)
                    continue
                else:
                    break

            # ---------- pick queue ----------
            lvl = min(i for i in range(self.num_levels) if queues[i])

            # simple latency-aware choice inside level (helps JCT)
            def latency_priority(j: Job) -> float:
                so_far = max(0.0, time - j.arrival_time)
                exp_slow = (so_far + j.remaining_time) / max(j.estimated_compute_ms, 1.0)
                size_factor = 1.0 / np.log1p(j.estimated_compute_ms)
                return 0.7 * exp_slow + 0.3 * size_factor

            job = max(queues[lvl], key=latency_priority)
            queues[lvl].remove(job)
            job.current_queue_level = lvl

            if job.start_time is None:
                job.start_time = time

            base_q = self.base_quanta[lvl]
            quantum = base_q * job.quantum_scale
            run_time = max(1.0, min(quantum, job.remaining_time))

            time += run_time
            job.total_run_time += run_time
            job.remaining_time -= run_time

            handle_arrivals(time)

            sojourn = time - job.arrival_time
            slowdown = sojourn / max(job.estimated_compute_ms, 1.0)
            job.wait_time = sojourn - job.total_run_time

            # ---------- per-tenant slowdown tracking ----------
            if job.tenant_id not in tenant_stats:
                tenant_stats[job.tenant_id] = []
            tenant_stats[job.tenant_id].append(slowdown)
            tenant_avg_slow = float(np.mean(tenant_stats[job.tenant_id]))

            if tenant_stats:
                global_avg_slow = float(
                    np.mean([np.mean(v) for v in tenant_stats.values()])
                )
            else:
                global_avg_slow = slowdown

            deadline_slack = None
            if job.qos_deadline_s is not None:
                deadline_slack = job.qos_deadline_s - (sojourn / 1000.0)

            gpu_util = current_gpu_util()

            if job.remaining_time <= 0:
                job.completion_time = time
                continue

            # ---------- ML + fairness-aware feedback ----------
            new_lvl, new_qscale = self.ml_model.predict_next_queue(
                job,
                time_now=time,
                slowdown=slowdown,
                deadline_slack=deadline_slack,
                tenant_slowdown=tenant_avg_slow,
                gpu_util=gpu_util,
            )

            # fairness bump: if this tenant is 20% worse than global avg, move job up one level
            if tenant_avg_slow > 1.2 * global_avg_slow:
                new_lvl = max(0, int(new_lvl) - 1)

            new_lvl = max(0, min(self.num_levels - 1, int(new_lvl)))
            job.current_queue_level = new_lvl
            job.quantum_scale = new_qscale
            queues[new_lvl].append(job)

        return jobs



# =========================
# MLBMFS-DA (PCIe-aware)
# =========================

class MLBMFSDA_Scheduler(MLBMFSScheduler):
    def __init__(self, name: str, total_gpus: int, num_levels: int = 3, num_pcie_groups: int = 4):
        super().__init__(name, total_gpus, num_levels)
        self.num_pcie_groups = num_pcie_groups
        self.gpu_to_group = {i: i % num_pcie_groups for i in range(total_gpus)}

    def run(self, jobs: List[Job]) -> List[Job]:
        time = 0.0
        jobs_sorted = sorted(jobs, key=lambda j: j.arrival_time)
        queues: List[List[Job]] = [[] for _ in range(self.num_levels)]
        idx = 0
        tenant_stats: Dict[int, List[float]] = {}
        job_group: Dict[int, int] = {}

        # safety to avoid infinite spinning
        step_count = 0
        MAX_STEPS = 5_000_000

        def compute_pcie_group_loads() -> Dict[int, float]:
            loads = {g: 0.0 for g in range(self.num_pcie_groups)}
            for j in jobs:
                if j.completion_time is None and j.job_id in job_group:
                    g = job_group[j.job_id]
                    loads[g] += j.num_gpus
            return loads

        def handle_arrivals(t: float):
            nonlocal idx
            while idx < len(jobs_sorted) and jobs_sorted[idx].arrival_time <= t:
                j = jobs_sorted[idx]
                cluster_state: Dict[str, Any] = {}
                lvl, qscale = self.ml_model.predict_initial_queue(j, cluster_state)
                lvl = max(0, min(self.num_levels - 1, int(lvl)))
                j.current_queue_level = lvl
                j.quantum_scale = qscale
                queues[lvl].append(j)

                # initial PCIe group: least loaded
                group_loads = compute_pcie_group_loads()
                target_group = min(group_loads, key=group_loads.get)
                job_group[j.job_id] = target_group

                idx += 1

        def current_gpu_util() -> float:
            unfinished = sum(1 for j in jobs if j.completion_time is None)
            return unfinished / max(len(jobs), 1)

        handle_arrivals(time)

        while any(j.completion_time is None for j in jobs):
            step_count += 1
            if step_count > MAX_STEPS:
                print("[MLBMFS-DA][WARN] Reached MAX_STEPS, forcing stop.")
                break

            if all(len(q) == 0 for q in queues):
                if idx < len(jobs_sorted):
                    time = jobs_sorted[idx].arrival_time
                    handle_arrivals(time)
                    continue
                else:
                    break

            # choose highest non-empty level
            lvl = min(i for i in range(self.num_levels) if queues[i])

            # PCIe-aware: choose job with lowest PCIe penalty in that level
            group_loads = compute_pcie_group_loads()

            def job_penalty(j: Job) -> float:
                g = job_group.get(j.job_id, 0)
                return self.ml_model.pcie_penalty(j, group_loads, g)

            queues[lvl].sort(key=job_penalty)
            job = queues[lvl].pop(0)
            job.current_queue_level = lvl

            if job.start_time is None:
                job.start_time = time

            base_q = self.base_quanta[lvl]
            quantum = base_q * job.quantum_scale
            run_time = max(1.0, min(quantum, job.remaining_time))

            time += run_time
            job.total_run_time += run_time
            job.remaining_time -= run_time

            handle_arrivals(time)

            sojourn = time - job.arrival_time
            slowdown = sojourn / max(job.estimated_compute_ms, 1.0)
            job.wait_time = sojourn - job.total_run_time

            if job.tenant_id not in tenant_stats:
                tenant_stats[job.tenant_id] = []
            tenant_stats[job.tenant_id].append(slowdown)
            tenant_avg_slow = float(np.mean(tenant_stats[job.tenant_id]))

            deadline_slack = None
            if job.qos_deadline_s is not None:
                deadline_slack = job.qos_deadline_s - (sojourn / 1000.0)

            gpu_util = current_gpu_util()

            if job.remaining_time <= 0:
                job.completion_time = time
                continue

            # feedback: same ML + fairness/deadline awareness as parent
            new_lvl, new_qscale = self.ml_model.predict_next_queue(
                job,
                time_now=time,
                slowdown=slowdown,
                deadline_slack=deadline_slack,
                tenant_slowdown=tenant_avg_slow,
                gpu_util=gpu_util,
            )
            new_lvl = max(0, min(self.num_levels - 1, int(new_lvl)))
            job.current_queue_level = new_lvl
            job.quantum_scale = new_qscale
            queues[new_lvl].append(job)

        return jobs

# =========================
# QoS Metrics
# =========================

def compute_qos_metrics(jobs: List[Job]) -> Dict[str, float]:
    completion_times = []
    slowdowns = []
    tenant_slowdowns: Dict[int, List[float]] = {}
    deadlines_met = 0
    deadlines_total = 0

    for j in jobs:
        if j.completion_time is None:
            continue
        jct = j.completion_time - j.arrival_time
        completion_times.append(jct)
        sld = jct / max(j.estimated_compute_ms, 1.0)
        slowdowns.append(sld)

        tenant_slowdowns.setdefault(j.tenant_id, []).append(sld)

        if j.qos_deadline_s is not None:
            deadlines_total += 1
            if jct <= j.qos_deadline_s * 1000.0:
                deadlines_met += 1

    if not completion_times:
        return {}

    throughput = len(completion_times) / (max(j.completion_time for j in jobs) / 1000.0)  # jobs/sec
    avg_jct = float(np.mean(completion_times))
    avg_slowdown = float(np.mean(slowdowns))

    per_tenant_avg = [float(np.mean(v)) for v in tenant_slowdowns.values()]
    fairness = jain_fairness(per_tenant_avg)

    deadline_ratio = (deadlines_met / deadlines_total) if deadlines_total > 0 else 1.0

    return {
        "throughput_jobs_per_s": throughput,
        "avg_jct_ms": avg_jct,
        "avg_slowdown": avg_slowdown,
        "tenant_fairness_jain": fairness,
        "deadline_satisfaction_ratio": deadline_ratio,
    }


# =========================
# Plotting
# =========================


def plot_qos_comparison(results: Dict[str, Dict[str, float]]):
    schedulers = list(results.keys())
    metrics = list(next(iter(results.values())).keys())

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        vals = [results[s][metric] for s in schedulers]
        x = np.arange(len(schedulers))

        ax.bar(x, vals)
        ax.set_xticks(x)
        ax.set_xticklabels(schedulers, rotation=20)
        ax.set_title(metric)
        ax.set_ylabel(metric)

    # remove any unused subplots (we have 5 metrics, 6 axes)
    for k in range(len(metrics), len(axes)):
        fig.delaxes(axes[k])

    fig.tight_layout()
    fig.savefig("qos_comparison_all1.png", dpi=300)
    print("[PLOT] Saved qos_comparison_all1.png")

    # optional if you still want to see it
    plt.show()

def plot_throughput_vs_workload(trace_root: str, total_gpus: int):
    """
    Run all schedulers on varying workload sizes (N jobs)
    and plot throughput_jobs_per_s vs N.
    """
    Ns = [500, 1000, 2000, 5000]
    sched_names = ["FIFO", "RR", "StaticPrio", "MLBMFS", "MLBMFS-DA"]
    throughput: Dict[str, List[float]] = {name: [] for name in sched_names}

    for N in Ns:
        base_jobs = load_jobs_from_philly(trace_root, max_jobs=N)
        print(f"\n[WORKLOAD] N={N} jobs")

        # build fresh schedulers for this N
        schedulers = [
            FIFOScheduler("FIFO", total_gpus),
            RRScheduler("RR", total_gpus, quantum_ms=10_000.0),
            StaticPriorityScheduler("StaticPrio", total_gpus),
            MLBMFSScheduler("MLBMFS", total_gpus),
            MLBMFSDA_Scheduler("MLBMFS-DA", total_gpus),
        ]

        for sched in schedulers:
            jobs_copy = copy.deepcopy(base_jobs)
            print(f"  [RUN] {sched.name} (N={N})")
            sched.run(jobs_copy)
            metrics = compute_qos_metrics(jobs_copy)
            thr = metrics["throughput_jobs_per_s"]
            throughput[sched.name].append(thr)
            print(f"    throughput_jobs_per_s = {thr:.6f}")

    # ---- plot throughput vs N ----
    x = np.arange(len(Ns))
    plt.figure(figsize=(8, 5))
    for name in sched_names:
        plt.plot(Ns, throughput[name], marker="o", label=name)

    plt.xlabel("Number of jobs (N)")
    plt.ylabel("throughput_jobs_per_s")
    plt.title("Throughput vs Workload Size (Philly subset)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.legend()

    # save + show
    out_name = "throughput_vs_workload.png"
    try:
        os.makedirs(PLOTS_OUT_DIR, exist_ok=True)
        out_path = os.path.join(PLOTS_OUT_DIR, out_name)
    except NameError:
        # if PLOTS_OUT_DIR not defined, save in current dir
        out_path = out_name

    plt.tight_layout()
    plt.savefig(out_path)
    print(f"[PLOT] Saved throughput vs workload plot to {out_path}")
    plt.show()

# =========================
# Driver
# =========================

def main():
    # -------- existing single-N QoS experiment --------
    base_jobs = load_jobs_from_philly(TRACE_ROOT, max_jobs=MAX_JOBS_SUBSET)
    export_jobs_to_csv(base_jobs, OUT_JOBS_CSV)

    schedulers = [
        FIFOScheduler("FIFO", TOTAL_GPUS),
        RRScheduler("RR", TOTAL_GPUS, quantum_ms=10_000.0),
        StaticPriorityScheduler("StaticPrio", TOTAL_GPUS),
        MLBMFSScheduler("MLBMFS", TOTAL_GPUS),
        MLBMFSDA_Scheduler("MLBMFS-DA", TOTAL_GPUS),
    ]

    results: Dict[str, Dict[str, float]] = {}

    for sched in schedulers:
        jobs_copy = copy.deepcopy(base_jobs)
        print(f"[RUN] Scheduler: {sched.name}")
        sched.run(jobs_copy)
        metrics = compute_qos_metrics(jobs_copy)
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}")
        results[sched.name] = metrics

    print("\n[SUMMARY] QoS metrics per scheduler:")
    for name, metrics in results.items():
        print(f"- {name}")
        for k, v in metrics.items():
            print(f"    {k}: {v:.4f}")

    # QoS bar plots (throughput, jct, slowdown, fairness, deadline)
    plot_qos_comparison(results)

    # -------- NEW: varying workload sizes, throughput comparison --------
    plot_throughput_vs_workload(TRACE_ROOT, TOTAL_GPUS)




if __name__ == "__main__":
    main()
