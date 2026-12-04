"""线性文本分类器：L2 多项逻辑回归（小样本强基线）。"""
from __future__ import annotations

import numpy as np

from .features import combine


class LinearTextClassifier:
    def __init__(self, feature_mode: str = "hybrid", tokenizer=None,
                 epochs: int = 300, lr: float = 0.5, l2: float = 1e-4):
        self.feature_mode = feature_mode
        self.tokenizer = tokenizer
        self.epochs = epochs
        self.lr = lr
        self.l2 = l2
        self.classes = ["good", "bad"]
        self.weights = None
        self.bias = None

    def fit(self, texts, labels):
        X = combine(texts, mode=self.feature_mode, tokenizer=self.tokenizer)
        y = np.asarray([0 if label == "good" else 1 for label in labels])
        n, dim = X.shape
        counts = np.bincount(y, minlength=2).astype(float)
        weights = np.where(counts > 0, n / (2 * np.maximum(counts, 1)), 1.0)
        self.weights = np.zeros((dim, 2))
        self.bias = np.zeros(2)
        for _ in range(self.epochs):
            logits = X @ self.weights + self.bias
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            errors = (probs - np.eye(2)[y]) * weights[y, None]
            self.weights -= self.lr * (X.T @ errors / n + self.l2 * self.weights)
            self.bias -= self.lr * errors.mean(axis=0)
        return self

    def predict_proba(self, text: str):
        X = combine([text], mode=self.feature_mode, tokenizer=self.tokenizer)
        logits = X @ self.weights + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return (probs / probs.sum(axis=1, keepdims=True))[0]

    def classify(self, text: str):
        probs = self.predict_proba(text)
        index = int(np.argmax(probs))
        return self.classes[index], float(probs[index])
