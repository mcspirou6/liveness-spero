"""Presentation-attack metrics following ISO/IEC 30107-3 vocabulary.

Label convention: 0 = real (bona fide), 1 = spoof (attack).
Score convention: p(spoof) in [0, 1].

- APCER: Attack Presentation Classification Error Rate = fraction of spoof
  presentations wrongly classified as real.
- BPCER: Bona fide Presentation Classification Error Rate = fraction of real
  presentations wrongly classified as spoof.
- ACER: average of APCER and BPCER.
- EER: equal error rate, computed by sweeping the threshold.
- AUC: area under the ROC curve (rank-based, tie-aware).
"""

from __future__ import annotations

import math

import numpy as np


def _auc(scores: np.ndarray, labels: np.ndarray) -> float:
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks_sorted = np.empty(len(scores), dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks_sorted[i : j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = ranks_sorted
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _eer(scores: np.ndarray, labels: np.ndarray) -> float:
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    desc = np.argsort(-scores, kind="mergesort")
    y = labels[desc]
    tps = np.cumsum(y == 1)
    fps = np.cumsum(y == 0)
    fnr = 1.0 - tps / n_pos
    fpr = fps / n_neg
    diff = fnr - fpr
    idx = int(np.argmax(diff <= 0))
    if idx == 0:
        return float((fpr[0] + fnr[0]) / 2.0)
    d0, d1 = float(diff[idx - 1]), float(diff[idx])
    w = d0 / (d0 - d1) if d0 != d1 else 0.0
    return float(fpr[idx - 1] + w * (fpr[idx] - fpr[idx - 1]))


def compute_metrics(labels, scores, threshold: float = 0.5) -> dict:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pred = (scores >= threshold).astype(np.int64)
    spoof = labels == 1
    real = labels == 0
    apcer = float((pred[spoof] == 0).mean()) if spoof.any() else float("nan")
    bpcer = float((pred[real] == 1).mean()) if real.any() else float("nan")
    acer = float((apcer + bpcer) / 2.0)
    auc = _auc(scores, labels)
    eer = _eer(scores, labels)
    tn = int(((pred == 0) & real).sum())
    fp = int(((pred == 1) & real).sum())
    fn = int(((pred == 0) & spoof).sum())
    tp = int(((pred == 1) & spoof).sum())
    acc = float((pred == labels).mean()) if len(labels) else float("nan")
    return {
        "threshold": threshold,
        "acer": round(acer, 4),
        "apcer": round(apcer, 4),
        "bpcer": round(bpcer, 4),
        "eer": round(eer, 4),
        "auc": round(auc, 4),
        "accuracy": round(acc, 4),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "n_real": int(real.sum()),
        "n_spoof": int(spoof.sum()),
    }


def roc_points(labels, scores, max_points: int = 400):
    """Return (fpr, tpr) arrays for plotting; threshold sweeps from +inf to -inf."""
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-scores, kind="mergesort")
    y = labels[order]
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    tps = np.cumsum(y == 1) / n_pos
    fps = np.cumsum(y == 0) / n_neg
    fpr = np.concatenate([[0.0], fps])
    tpr = np.concatenate([[0.0], tps])
    if len(fpr) > max_points:
        idx = np.linspace(0, len(fpr) - 1, max_points).astype(int)
        fpr, tpr = fpr[idx], tpr[idx]
    return fpr, tpr


def is_finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))
