"""Predictive metrics and synchronized end-to-end runtime measurements."""
import os
import threading
import time

import numpy as np
import psutil
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             log_loss, precision_score, recall_score, roc_auc_score)


def scores(y, probabilities):
    pred = probabilities.argmax(1)
    result = {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
              "log_loss": log_loss(y, probabilities, labels=np.arange(probabilities.shape[1]))}
    if probabilities.shape[1] == 2:
        result.update(precision=precision_score(y, pred, zero_division=0),
                      recall=recall_score(y, pred, zero_division=0),
                      auroc=roc_auc_score(y, probabilities[:, 1]),
                      average_precision=average_precision_score(y, probabilities[:, 1]),
                      false_positive_rate=float(np.mean(pred[np.asarray(y) == 0] == 1)))
    return {key: float(value) for key, value in result.items()}


def bootstrap_accuracy(y, probabilities, seed=42):
    rng = np.random.default_rng(seed)
    correct = probabilities.argmax(1) == np.asarray(y)
    means = [correct[rng.integers(0, len(y), len(y))].mean() for _ in range(1000)]
    return np.quantile(means, [0.025, 0.975]).tolist()


def runtime(predict, texts, sync=lambda: None, repeats=3, batch_size=32, min_trial_s=.2):
    """Include tokenization, pooling, normalization, and classifier; exclude loading/training."""
    sample = list(texts[:128])
    predict(sample[:min(8, len(sample))])
    sync()
    process = psutil.Process()
    peak = [process.memory_info().rss]
    finished = threading.Event()

    def monitor():
        while not finished.wait(0.005):
            peak[0] = max(peak[0], process.memory_info().rss)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    elapsed, cpu, batches, counts = [], [], [], []
    try:
        for _ in range(repeats):
            sync()
            t0, c0 = time.perf_counter(), time.process_time()
            count = 0
            while count == 0 or time.perf_counter() - t0 < min_trial_s:
                for start in range(0, len(sample), batch_size):
                    b0 = time.perf_counter()
                    predict(sample[start:start + batch_size])
                    sync()
                    batches.append(time.perf_counter() - b0)
                count += len(sample)
            elapsed.append(time.perf_counter() - t0)
            cpu.append(time.process_time() - c0)
            counts.append(count)
        singles = []
        for text in sample[:32]:
            sync()
            t0 = time.perf_counter()
            predict([text])
            sync()
            singles.append(time.perf_counter() - t0)
    finally:
        finished.set()
        watcher.join()
    per_record_cpu = np.asarray(cpu) / np.asarray(counts)
    return {"records_per_second": float(np.median(np.asarray(counts) / np.asarray(elapsed))),
            "cpu_ms_per_record": float(np.median(per_record_cpu) * 1000),
            "cpu_percent_one_core": float(100 * np.sum(cpu) / np.sum(elapsed)),
            "single_p50_ms": float(np.median(singles) * 1000),
            "single_p95_ms": float(np.quantile(singles, .95) * 1000),
            "batch_p50_ms": float(np.median(batches) * 1000),
            "batch_p95_ms": float(np.quantile(batches, .95) * 1000),
            "process_peak_rss_mib": peak[0] / 2**20,
            "repeats": repeats, "timed_records_per_repeat": counts, "batch_size": batch_size,
            "unique_timed_records": len(sample), "single_latency_samples": min(32, len(sample)),
            "trial_wall_s": elapsed, "trial_cpu_s": cpu}


def environment(threads, device):
    import platform
    import torch
    import transformers
    import sklearn
    return {"platform": platform.platform(), "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)),
            "threads": threads, "device": device, "torch": torch.__version__,
            "transformers": transformers.__version__, "sklearn": sklearn.__version__,
            "host_load_average": os.getloadavg(),
            "memory_available_gib": psutil.virtual_memory().available / 2**30}
