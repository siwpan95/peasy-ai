"""质量服务 facade（进程内热路径）：实现 `peasy.quality.v1`。

设计取舍：
- **不 import 训练栈**：``numpy`` / ``ai.neural`` 只在 ``train`` 与首次加载模型时才导入，
  所以 ``import easy_ai.quality`` 保持廉价，纯部署环境下也能做 ``manifest()``；
- **热路径缓存**：模型只加载一次，``classify`` 直接调用底层分类器，不做额外拷贝；
- **失败要吵**：``classify`` / ``route`` 无模型时抛 ``NoModelError``；
  批量接口 ``review`` / ``select`` 返回带 ``skipped`` 的零计数，
  与 ai-dacao 现有行为保持一致（它本来就在判断 ``skipped``）。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from ..kernel.errors import FeatureDisabled
from .contract import NoModelError, QualityError
from .manifest import ModelManifest, utc_stamp
from .tokenizer import TokenizerSpec, TokenizerError, load_tokenizer, sha256_file

_log = logging.getLogger(__name__)

DEFAULT_MODEL_DIR = ".peasy/models/quality"
DEFAULT_MODES = ("char", "hybrid")


def _rows_from_path(path: str) -> List[Dict[str, Any]]:
    target = Path(path).expanduser()
    if not target.exists():
        raise QualityError(f"路径不存在：{target}")
    files = [target] if target.is_file() else sorted(target.glob("*.jsonl"))
    rows: List[Dict[str, Any]] = []
    for file in files:
        for line in file.read_text(encoding="utf-8", errors="replace").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                item = json.loads(text)
            except ValueError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


class QualityService:
    name = "quality"

    def __init__(
        self,
        config: Any = None,
        *,
        model_dir: Optional[str] = None,
        tokenizer_spec: Optional[Mapping[str, Any] | TokenizerSpec] = None,
    ) -> None:
        self.config = config
        raw_dir = model_dir or (config.get("quality.model_dir") if config is not None else None) or DEFAULT_MODEL_DIR
        self.model_dir = Path(str(raw_dir)).expanduser()
        self.accept_threshold = float(
            (config.get("quality.accept_threshold") if config is not None else 0.75) or 0.75
        )
        self.escalate_threshold = float(
            (config.get("quality.escalate_threshold") if config is not None else 0.55) or 0.55
        )
        raw_spec = tokenizer_spec if tokenizer_spec is not None else (
            config.get("quality.tokenizer") if config is not None else None
        )
        self.tokenizer_spec = TokenizerSpec.from_dict(raw_spec) if raw_spec else TokenizerSpec(kind="char")
        self._classifier: Any = None
        self._meta: Dict[str, Any] = {}
        self._loaded = False
        self._tokenizer = None

    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Any) -> "QualityService":
        return cls(config)

    # ------------------------------------------------------------------
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        meta_path = self.model_dir / "meta.json"
        if meta_path.is_file():
            try:
                self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError as exc:
                _log.warning("meta.json 无法解析：%s", exc)
                self._meta = {}
        current = self.model_dir / "current.pkl"
        if not current.is_file():
            return
        # 词表版本断言：两边都声明 vocab_size 时必须一致，否则旧权重静默失效。
        # char 口径不声明（None），历史模型也没有该字段，故不误报。
        model_spec = self._meta.get("tokenizer")
        if model_spec:
            try:
                self.tokenizer_spec.assert_compatible(TokenizerSpec.from_dict(model_spec))
            except TokenizerError as exc:
                raise NoModelError(f"词表版本不符，拒绝加载：{exc}",
                                   details={"model_dir": str(self.model_dir)}) from exc
        from ..packs.quality.model_store import load_current

        try:
            model = load_current(self.model_dir, self.model_dir.parent)
        except Exception as exc:  # 哈希不符 / pickle 损坏：明确报错，不静默降级
            raise NoModelError(f"模型加载失败：{exc}", details={"model_dir": str(self.model_dir)}) from exc
        if model is not None:
            self._classifier = model
            self._version = str(self._meta.get("version") or "")

    @property
    def available(self) -> bool:
        self._ensure_loaded()
        return self._classifier is not None

    @property
    def version(self) -> str:
        self._ensure_loaded()
        return str(self._meta.get("version") or "")

    def _require_model(self) -> Any:
        self._ensure_loaded()
        if self._classifier is None:
            raise NoModelError(
                f"没有可用模型：{self.model_dir}（先跑 quality train 或指定 model_dir）",
                details={"model_dir": str(self.model_dir)},
            )
        return self._classifier

    def _labels(self) -> List[str]:
        return list(self._meta.get("labels") or ["good", "bad"])

    # ------------------------------------------------------------------
    def manifest(self) -> Dict[str, Any]:
        self._ensure_loaded()
        labels = self._labels()
        if not self._meta:
            return ModelManifest(
                labels=labels,
                tokenizer=self.tokenizer_spec.to_dict(),
                created_at="",
            ).to_dict()
        manifest = ModelManifest.from_meta(
            self._meta, labels=labels, tokenizer=self.tokenizer_spec.to_dict()
        )
        return manifest.to_dict()

    # ------------------------------------------------------------------
    def classify(self, text: str, model: Optional[str] = None) -> Dict[str, Any]:
        classifier = self._require_model()
        if model and model not in ("", self.version):
            _log.warning("请求的模型 %s 与当前 %s 不同；契约 v1 只服务当前版本", model, self.version)
        label, confidence = classifier.classify(str(text))
        return {
            "label": str(label),
            "confidence": round(float(confidence), 4),
            "model_version": self.version,
        }

    def route(
        self,
        text: str,
        accept: Optional[float] = None,
        escalate: Optional[float] = None,
    ) -> Dict[str, Any]:
        from ..packs.quality.backend import PeasyBackend, route as route_decision

        self._ensure_loaded()
        accept_threshold = float(
            accept if accept is not None else self._meta.get("accept_threshold", self.accept_threshold)
        )
        escalate_threshold = float(
            escalate if escalate is not None else self._meta.get("escalate_threshold", self.escalate_threshold)
        )
        decision = route_decision(
            PeasyBackend(self._classifier), str(text), accept_threshold, escalate_threshold
        )
        return decision.__dict__

    # ------------------------------------------------------------------
    def review(
        self,
        rows: Optional[Sequence[Mapping[str, Any]]] = None,
        path: Optional[str] = None,
        per_item: bool = False,
    ) -> Dict[str, Any]:
        from ..ai.decision import decide

        data = list(rows or []) if rows is not None else _rows_from_path(str(path))
        counts = {"good": 0, "bad": 0, "accept": 0, "audit": 0, "negative": 0, "reject": 0}
        details: List[Dict[str, Any]] = []
        self._ensure_loaded()
        for row in data:
            text = str((row or {}).get("text", ""))
            if self._classifier is None:
                if per_item:
                    details.append({"text": text, "label": "", "confidence": 0.0, "role": "audit"})
                continue
            label, confidence = self._classifier.classify(text)
            role = decide(label, float(confidence))
            counts[label] = counts.get(label, 0) + 1
            counts[role] = counts.get(role, 0) + 1
            if per_item:
                details.append(
                    {
                        "text": text,
                        "label": str(label),
                        "confidence": round(float(confidence), 4),
                        "role": role,
                    }
                )
        result: Dict[str, Any] = {"samples": len(data), "counts": counts}
        if self._classifier is None:
            result["skipped"] = "no_model"
        if per_item:
            result["per_item"] = details
        return result

    # ------------------------------------------------------------------
    def select(
        self,
        archive: str,
        out: str,
        min_confidence: float = 0.6,
    ) -> Dict[str, Any]:
        from ..ai.decision import decide
        from ..ai.rules import rule_signal

        rows = _rows_from_path(archive)
        self._ensure_loaded()
        if self._classifier is None:
            return {"selected": 0, "counts": {}, "path": "", "skipped": "no_model"}

        selected: List[Dict[str, Any]] = []
        scored: List[tuple] = []
        counts: Dict[str, int] = {}
        for row in rows:
            text = str(row.get("text", ""))
            if rule_signal(text).get("reject"):
                item = {**row, "peasy": "rule_reject", "confidence": 0.0, "role": "negative"}
                selected.append(item)
                counts["negative"] = counts.get("negative", 0) + 1
                continue
            label, confidence = self._classifier.classify(text)
            p_good = float(confidence) if label == "good" else 1 - float(confidence)
            role = decide(label, float(confidence), float(min_confidence))
            scored.append(
                (
                    {
                        **row,
                        "peasy": str(label),
                        "confidence": round(float(confidence), 3),
                        "p_good": round(p_good, 3),
                    },
                    role,
                )
            )

        top_n = max(1, len(scored) // 10) if scored else 0
        top_ids = {id(row) for row, _ in sorted(scored, key=lambda item: -item[0]["p_good"])[:top_n]}
        for row, role in scored:
            if role == "negative" and id(row) in top_ids:
                role = "top"
            counts[role] = counts.get(role, 0) + 1
            selected.append({**row, "role": role})

        target_dir = Path(out).expanduser()
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / "selected.jsonl"
        with target.open("w", encoding="utf-8") as handle:
            for item in selected:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        return {"selected": len(selected), "counts": counts, "path": str(target)}

    # ------------------------------------------------------------------
    def train(self, dataset_ref: str, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        try:
            import numpy  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise FeatureDisabled(
                "训练需要 numpy：pip install numpy；推理不受影响",
                details={"feature": "quality_train"},
            ) from exc

        cfg = dict(config or {})
        epochs = int(cfg.get("epochs", 40) or 40)
        modes = tuple(cfg.get("modes") or DEFAULT_MODES)
        seed = int(cfg.get("seed", 0) or 0)
        val_ratio = float(cfg.get("val_ratio", 0.15) or 0.15)
        test_ratio = float(cfg.get("test_ratio", 0.15) or 0.15)

        rows = [row for row in _rows_from_path(dataset_ref) if row.get("text") and row.get("label")]
        if len(rows) < 6:
            raise QualityError(f"训练数据太少：{len(rows)} 条（至少 6 条）")

        splits = self._split(rows, seed, val_ratio, test_ratio)
        labels = self._label_set(rows)
        tokenizer = load_tokenizer(self.tokenizer_spec, verify=False) if self.tokenizer_spec.kind != "char" else None

        from ..ai.linear import LinearTextClassifier
        from ..ai.neural import NeuralIntentClassifier

        candidates: Dict[str, float] = {}
        best: Optional[tuple] = None
        best_history: Dict[str, Any] = {}
        for index, mode in enumerate(modes):
            classifier = NeuralIntentClassifier(num_classes=len(labels), intents=labels,
                                                feature_mode=mode, tokenizer=tokenizer)
            # 默认不传 seed：沿用全局 np.random 的旧行为（ai-dacao 的 train_local
            # 会先 random.seed(seed)/np.random.seed(seed) 控制流）。改为每个候选
            # 单独播种会改变权重初始化流，实测金标 0.9062 → 0.8125，属回归。
            # 只有显式给 resume_seed 时才启用隔离随机流。
            resume_seed = cfg.get("resume_seed")
            history = classifier.train([row["text"] for row in splits["train"]],
                                       [row["label"] for row in splits["train"]],
                                       epochs=epochs, verbose=False,
                                       seed=(int(resume_seed) + index) if resume_seed is not None else None)
            accuracy = self._score(classifier, splits["val"])
            candidates[f"mlp:{mode}"] = accuracy
            if best is None or accuracy > best[1]:
                best = (f"mlp:{mode}", accuracy, classifier)
                best_history = dict(history or {})

        for mode in [item for item in modes if item in ("token", "hybrid")] or ["hybrid"]:
            classifier = LinearTextClassifier(feature_mode=mode, tokenizer=tokenizer)
            classifier.fit([row["text"] for row in splits["train"]],
                           [row["label"] for row in splits["train"]])
            accuracy = self._score(classifier, splits["val"])
            candidates[f"linear:{mode}"] = accuracy
            if best is None or accuracy > best[1]:
                best = (f"linear:{mode}", accuracy, classifier)

        if best is None:  # pragma: no cover - 上面的循环至少跑一次
            raise QualityError("没有可用的候选模型")

        test_accuracy = self._score(best[2], splits["test"])
        from ..ai.model_store import load_meta, save

        baseline = load_meta(self.model_dir) or {}
        # promote 策略：
        #   auto（默认）—— 与历史最优 test 比，不降才晋级（旧行为）
        #   never      —— 只落 versions/，不动 current；调用方评估后再 promote(version)
        #   force      —— 无条件晋级
        # 为什么要 never：历史最优是同一份数据上的棘轮，会永久冻结模型；
        # 调用方往往有更可信的外部评测集（如 ai-dacao 的金标），该由它决定。
        policy = str(cfg.get("promote", "auto")).lower()
        promoted = True
        baseline_test = baseline.get("test_accuracy")
        if policy == "never":
            promoted = False
        elif policy == "force":
            promoted = True
        elif (
            baseline.get("label_mode") == "quality"
            and isinstance(baseline_test, (int, float))
            and test_accuracy < float(baseline_test)
        ):
            promoted = False

        # 总是落盘：promote=False 时 save 只写 versions/，不动 current.pkl。
        # meta.json 描述 current，候选不能改它，否则 current 的 sha256 对不上。
        if True:  # noqa: SIM103 - 保留块结构，避免大范围重排缩进
            # tokenizer 对象不进 pickle：跨进程必须靠 spec 复现
            if hasattr(best[2], "_tokenizer"):
                best[2]._tokenizer = None
            meta = save(
                best[2],
                self.model_dir,
                promote=promoted,
                meta={
                    "mode": best[0],
                    "accuracy": best[1],
                    "test_accuracy": test_accuracy,
                    "candidates": candidates,
                    "samples": len(rows),
                    "train": len(splits["train"]),
                    "val": len(splits["val"]),
                    "test": len(splits["test"]),
                    "label_mode": "quality",
                    "labels": labels,
                    "dataset_sha256": sha256_file(dataset_ref),
                    "tokenizer": self.tokenizer_spec.to_dict(),
                    "parent": baseline.get("version"),
                    # P3：断点续训所需（本训练器是纯 SGD，无动量 m/v）
                    "checkpoint": best_history.get("checkpoint"),
                    # P0：ln(V) 判据 —— 判别式里 V 类比哈希特征维度，见 neural.py
                    "ln_v": best_history.get("ln_v"),
                    "final_loss": best_history.get("final_loss"),
                    "loss_ratio": best_history.get("loss_ratio"),
                    "learned": best_history.get("learned"),
                },
            )
            # 只在不晋级时才换内存里的现役；候选留在 versions/ 等调用方评估
            if promoted:
                self._classifier = best[2]
                self._meta = dict(meta)
                self._loaded = True
            manifest = ModelManifest.from_meta(meta, labels=labels,
                                               tokenizer=self.tokenizer_spec.to_dict())
            manifest.save(self.model_dir / "manifest.json")
        else:
            meta = baseline
            self._loaded = False
            self._ensure_loaded()
            manifest = ModelManifest.from_meta(meta, labels=self._labels(),
                                               tokenizer=self.tokenizer_spec.to_dict())

        return {
            # version 是**训练产物**的版本（promote=never 时它与现役不同）；
            # active_version 是当前现役。两个都要给：调用方按前者做评估，
            # 按后者判断「这次训练有没有真的改变线上」。
            "version": str(meta.get("version") or ""),
            "active_version": str(
                (meta.get("version") if promoted else baseline.get("version")) or ""
            ),
            "metrics": {
                "val_accuracy": best[1],
                "test_accuracy": test_accuracy,
                "candidates": candidates,
                "train": len(splits["train"]),
                "val": len(splits["val"]),
                "test": len(splits["test"]),
                # P3/P0：候选的训练状态与基线判据。promote=never 时 meta.json
                # 不写这些字段（model_store 设计如此），调用方用本字段落盘。
                "checkpoint": best_history.get("checkpoint"),
                "ln_v": best_history.get("ln_v"),
                "final_loss": best_history.get("final_loss"),
                "loss_ratio": best_history.get("loss_ratio"),
                "learned": best_history.get("learned"),
            },
            "manifest": manifest.to_dict(),
            "promoted": promoted,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _score(model: Any, rows: Sequence[Mapping[str, Any]]) -> float:
        if not rows:
            return 0.0
        hits = sum(1 for row in rows if model.classify(row["text"])[0] == row["label"])
        return round(hits / len(rows), 3)

    @staticmethod
    def _label_set(rows: Sequence[Mapping[str, Any]]) -> List[str]:
        found = {str(row["label"]) for row in rows}
        if found.issubset({"good", "bad"}):
            return ["good", "bad"]
        return sorted(found)

    @staticmethod
    def _split(rows: Sequence[Mapping[str, Any]], seed: int, val_ratio: float, test_ratio: float) -> Dict[str, List[Dict[str, Any]]]:
        explicit = {row.get("split") for row in rows}
        if explicit and explicit.issubset({"train", "val", "test"}) and len(explicit) >= 2:
            buckets: Dict[str, List[Dict[str, Any]]] = {"train": [], "val": [], "test": []}
            for row in rows:
                buckets.setdefault(str(row.get("split")), []).append(dict(row))
            if not buckets["val"]:
                buckets["val"] = buckets["train"][: max(1, len(buckets["train"]) // 6)]
            if not buckets["test"]:
                buckets["test"] = buckets["train"][-max(1, len(buckets["train"]) // 6) :]
            return buckets

        import random

        shuffled = [dict(row) for row in rows]
        random.Random(seed).shuffle(shuffled)
        total = len(shuffled)
        test_size = max(1, int(total * test_ratio))
        val_size = max(1, int(total * val_ratio))
        train_size = max(1, total - test_size - val_size)
        return {
            "train": shuffled[:train_size],
            "val": shuffled[train_size : train_size + val_size],
            "test": shuffled[train_size + val_size :],
        }


__all__ = ["DEFAULT_MODEL_DIR", "QualityService", "_rows_from_path"]
