"""指标：混淆矩阵、准确率、精确/召回/F1、ECE。

全是纯函数，输入是 ``[(expected, predicted)]`` 或带置信度的三元组，
输出是可直接进报告的 dict。空输入返回 0 而不是抛错 —— 报告要能表达「没数据」。
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

Pair = Tuple[str, str]


def _pairs(items: Iterable[Any]) -> List[Pair]:
    result: List[Pair] = []
    for item in items:
        if isinstance(item, Mapping):
            result.append((str(item.get("expected", "")), str(item.get("predicted", ""))))
        else:
            expected, predicted = item
            result.append((str(expected), str(predicted)))
    return result


def confusion(items: Iterable[Any]) -> Dict[str, Dict[str, int]]:
    table: Dict[str, Dict[str, int]] = {}
    for expected, predicted in _pairs(items):
        row = table.setdefault(expected or "(空)", {})
        row[predicted or "(空)"] = row.get(predicted or "(空)", 0) + 1
    return table


def accuracy(items: Iterable[Any]) -> float:
    pairs = _pairs(items)
    if not pairs:
        return 0.0
    return round(sum(1 for expected, predicted in pairs if expected == predicted) / len(pairs), 4)


def precision_recall_f1(items: Iterable[Any], positive: str = "good") -> Dict[str, float]:
    pairs = _pairs(items)
    if not pairs:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
    tp = sum(1 for expected, predicted in pairs if expected == positive and predicted == positive)
    fp = sum(1 for expected, predicted in pairs if expected != positive and predicted == positive)
    fn = sum(1 for expected, predicted in pairs if expected == positive and predicted != positive)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": tp + fn,
    }


def macro_f1(items: Iterable[Any]) -> float:
    pairs = _pairs(items)
    labels = sorted({expected for expected, _ in pairs})
    if not labels:
        return 0.0
    scores = [precision_recall_f1(pairs, positive=label)["f1"] for label in labels]
    return round(sum(scores) / len(scores), 4)


def ece(records: Sequence[Tuple[float, bool]], bins: int = 10) -> float:
    """期望校准误差：|平均置信度 - 实际准确率| 按桶加权。"""
    if not records:
        return 0.0
    buckets: List[List[Tuple[float, bool]]] = [[] for _ in range(max(1, bins))]
    for confidence, correct in records:
        value = min(max(float(confidence), 0.0), 1.0)
        index = min(int(value * bins), bins - 1)
        buckets[index].append((value, bool(correct)))
    total = len(records)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_conf = sum(item[0] for item in bucket) / len(bucket)
        mean_acc = sum(1 for item in bucket if item[1]) / len(bucket)
        error += abs(mean_conf - mean_acc) * (len(bucket) / total)
    return round(error, 4)


def summarize(
    items: Iterable[Any],
    *,
    confidences: Sequence[float] | None = None,
    positive: str = "good",
) -> Dict[str, Any]:
    pairs = _pairs(items)
    payload: Dict[str, Any] = {
        "samples": len(pairs),
        "accuracy": accuracy(pairs),
        "macro_f1": macro_f1(pairs),
        positive: precision_recall_f1(pairs, positive=positive),
        "confusion": confusion(pairs),
    }
    if confidences is not None and len(confidences) == len(pairs):
        records = [
            (float(confidences[index]), pairs[index][0] == pairs[index][1])
            for index in range(len(pairs))
        ]
        payload["ece"] = ece(records)
    return payload


__all__ = ["accuracy", "confusion", "ece", "macro_f1", "precision_recall_f1", "summarize"]
