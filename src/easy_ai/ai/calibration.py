"""置信度校准：temperature scaling + ECE。"""
from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / max(temperature, 1e-3)
    return _softmax(logits)


def fit_temperature(probs: np.ndarray, labels: np.ndarray, grid=None) -> float:
    """网格搜 T，最小化 NLL。probs 已是 softmax 概率。"""
    grid = grid or [round(0.5 + 0.1 * i, 2) for i in range(26)]
    best_t, best_nll = 1.0, float("inf")
    rows = np.arange(len(labels))
    for temperature in grid:
        calibrated = apply_temperature(probs, temperature)
        nll = -np.log(np.clip(calibrated[rows, labels], 1e-12, 1.0)).mean()
        if nll < best_nll:
            best_t, best_nll = temperature, float(nll)
    return best_t


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        mask = (confidence > low) & (confidence <= high)
        if mask.any():
            total += abs(confidence[mask].mean() - correct[mask].mean()) * mask.mean()
    return float(total)


def operating_threshold(probs, labels, target_precision: float = 0.9):
    """在验证集上选阈值：precision >= target 下最大化覆盖率。"""
    p_good = probs[:, 0]
    best = {"threshold": 0.95, "coverage": 0.0, "precision": 0.0}
    for step in range(50, 96):
        threshold = step / 100
        mask = p_good >= threshold
        if not mask.any():
            continue
        precision = float((labels[mask] == 0).mean())
        coverage = float(mask.mean())
        if precision >= target_precision and coverage > best["coverage"]:
            best = {"threshold": threshold, "coverage": round(coverage, 3),
                    "precision": round(precision, 3)}
    return best
