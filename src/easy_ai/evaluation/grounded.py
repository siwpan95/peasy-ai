"""引用接地：判断生成内容是否被检索片段支持。

口径见 `docs/LLM-MECHANISMS-2026-12-07.md` 二·L0。三个打分器按成本递增：

  LexicalSupport      claim 的 token 有多少出现在 evidence 里（覆盖率）
  IdfLexicalSupport   同上，但按 IDF 加权——稀有关键词（数字、专名）权重更高
  AttentionSupport    scaled dot-product attention：claim 每个 token 对 evidence 全部
                      token 做 softmax 加权，value 取 IDF。这是「注意力机制」在
                      接地任务上最小的可解释实现，无参数、无训练。

为什么先做无参注意力而不是 LSTM：断言-证据是**配对匹配**任务，归纳偏置是跨序列对齐；
LSTM 的时序递推在这里没有优势，还要额外训练数据与 GPU 时间。先用无参版本回答一个
更基础的问题——「序列对齐到底比词法强多少」。如果连注意力都赢不了 IDF 词法，
上 LSTM 只是增加成本。
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..knowledge.text import tokens
from .judge import Judge, JudgeVerdict

_CITE = re.compile(r"\[(\d+)\]")
_SENT = re.compile(r"[^。！？!?\n]+[。！？!?]?")
_CRITICAL = re.compile(r"\d+(?:\.\d+)?|[A-Za-z][A-Za-z0-9_\-]{1,}")
# 限定词：删掉它们就把「可以降低」变成「降低」——事实被加强，但字符几乎没变。
# 「约」要排除「约束/约定/条约/公约/制约」这类词，否则误伤正常句子。
_HEDGE = re.compile(r"(大约|约(?![束定会条公制])|通常|一般|往往|大概|可能|或许|左右|可以|能够|应该|多数|部分)")


# 同义限定词先归一，再比差集：「可以 → 能够」是同义替换，不是删限定词。
_HEDGE_ALIAS = {"能够": "可以", "可": "可以", "大约": "约", "大概": "约", "或许": "可能"}


def hedges(text: str) -> set:
    """句子里出现的限定词集合（已归一化）。"""
    return {_HEDGE_ALIAS.get(word, word) for word in _HEDGE.findall(text or "")}


def critical_tokens(text: str) -> set:
    """数字与英文专名：改动它们就是改事实，不是改措辞。

    「1750 亿 → 175 亿」「BERT → GPT」这类负例，词法覆盖率只掉几个百分点，
    任何平滑阈值都拦不住；把它们拎出来做硬约束，才能和「包含 → 有」这种
    同义改写区分开。
    """
    return {match.lower() for match in _CRITICAL.findall(text or "")}


def _token_set(text: str) -> set:
    return set(tokens(text))


def _char_overlap(a: str, b: str) -> float:
    """两个 token 的字面相似度；中文单字命中即高分。"""
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    common = len(set(a) & set(b))
    return common / max(len(set(a)), len(set(b)))


class LexicalSupport:
    name = "lexical"

    def score(self, claim: str, evidence: str) -> float:
        want = _token_set(claim)
        if not want:
            return 0.0
        have = _token_set(evidence)
        return len(want & have) / len(want)


class IdfLexicalSupport:
    """IDF 加权覆盖率 + 关键 token 硬约束。

    ``critical_penalty=0`` 时，claim 里出现但 evidence 里没有的数字/英文专名，
    直接把支持度压到 0——这是区分「改事实」与「改措辞」的分界线。
    """

    name = "idf-lexical"

    def __init__(
        self,
        corpus: Optional[Iterable[str]] = None,
        critical_penalty: float = 0.0,
        hedge_penalty: float = 0.3,
        hedge_floor: float = 0.8,
    ) -> None:
        self.df: Dict[str, int] = {}
        self.n = 0
        self.critical_penalty = float(critical_penalty)
        # hedge_penalty=1.0 表示关闭。默认 0.3：实测在 108 条集上 overclaim
        # 从 0/2 到 2/2，F1 0.9138 → 0.9298，其余类别不退化（AUC 微降 0.36pp）。
        # hedge_floor：只有其余部分高度重合才判过度断言，避免误伤正常的子句截取。
        self.hedge_penalty = float(hedge_penalty)
        self.hedge_floor = float(hedge_floor)
        if corpus:
            self.fit(corpus)

    def fit(self, corpus: Iterable[str]) -> "IdfLexicalSupport":
        self.df = {}
        docs = list(corpus)
        self.n = len(docs)
        for doc in docs:
            for token in _token_set(doc):
                self.df[token] = self.df.get(token, 0) + 1
        return self

    def idf(self, token: str) -> float:
        if self.n == 0:
            return 1.0
        return math.log((self.n + 1) / (self.df.get(token, 0) + 1)) + 1.0

    def explain(self, claim: str, evidence: str) -> Tuple[float, str]:
        """返回 (分数, 原因)。原因是组合路由的依据，不是分数高低。

        分数低有很多种低法：关键 token 缺失（critical）和限定词被删（hedge）
        都说明「事实被改了」，值得采信；而单纯覆盖率低可能只是表述不同，
        应该交给 NLI 判断。只看分数会把这两类混为一谈。
        """
        want = _token_set(claim)
        if not want:
            return 0.0, "empty"
        have = _token_set(evidence)
        total = sum(self.idf(token) for token in want)
        if total <= 0:
            return 0.0, "empty"
        hit = sum(self.idf(token) for token in want if token in have)
        base = hit / total

        if self.critical_penalty is not None and self.critical_penalty < 1.0:
            if critical_tokens(claim) - critical_tokens(evidence):
                return base * self.critical_penalty, "critical"
        if self.hedge_penalty < 1.0 and base >= self.hedge_floor:
            if hedges(evidence) - hedges(claim):
                return base * self.hedge_penalty, "hedge"
        return base, "none"

    def score(self, claim: str, evidence: str) -> float:
        return self.explain(claim, evidence)[0]


class AttentionSupport:
    """scaled dot-product attention，无参数。

    Q = claim tokens；K = V = evidence tokens；相似度用字面重叠；
    value 取 evidence token 的 IDF，避免停用词淹没信号。
    """

    name = "attention"

    def __init__(self, idf: Optional[IdfLexicalSupport] = None, temperature: float = 0.5) -> None:
        self.idf_model = idf or IdfLexicalSupport()
        self.temperature = float(temperature) if temperature > 0 else 0.5

    def score(self, claim: str, evidence: str) -> float:
        queries = list(_token_set(claim))
        keys = list(_token_set(evidence))
        if not queries or not keys:
            return 0.0

        weighted = 0.0
        total_weight = 0.0
        for query in queries:
            sims = [_char_overlap(query, key) for key in keys]
            peak = max(sims)
            if peak <= 0:
                support = 0.0
            else:
                # 注意力权重由相似度决定；再乘回相似度，避免 softmax 把
                # 「完全没匹配」的 token 也平均成中等分。
                exps = [math.exp((sim - peak) / self.temperature) for sim in sims]
                denom = sum(exps) or 1.0
                support = sum(weight * sim for weight, sim in zip(exps, sims)) / denom
            query_weight = self.idf_model.idf(query)
            weighted += query_weight * support
            total_weight += query_weight
        return weighted / total_weight if total_weight else 0.0


class NLIUnavailable(RuntimeError):
    """NLI 后端不可用（缺依赖、缺权重或显式关闭）。"""


class NLISupport:
    """基于 transformers 的 NLI 接地打分器（可选，**默认不启用**）。

    纪律（承接 `features.*` 默认 false）：
    - 懒加载：构造时不 import transformers，`available` 只做文件探测；
    - 缺依赖/缺权重 → `score()` 抛 `NLIUnavailable`，**不返回 0**：
      0 会被上游判成「不支持」，那是静默错误答案，比报错更糟；
    - 由 `build_support_scorer()` 决定是否降级，降级要在对象上留痕。

    模型约定：sequence-classification 头，label 里含 "entail" 的索引视为蕴含。
    **不要猜索引**：StructBERT 中文 NLI 的顺序是
    `{contradiction: 0, entailment: 1, neutral: 2}`，而 MNLI 是 `2`——
    猜错就会拿 neutral 的概率当蕴含概率，指标全错但不会报错。
    所以 `id2label` 认不出来时直接抛 `NLIUnavailable`，要求显式传 `entail_index`。
    """

    name = "nli"
    ENV_MODEL_DIR = "PEASY_NLI_MODEL_DIR"

    def __init__(
        self, model_dir: str = "", *, max_length: int = 512, entail_index: Optional[int] = None
    ) -> None:
        import os

        self.model_dir = str(model_dir or os.environ.get(self.ENV_MODEL_DIR) or "").strip()
        self.max_length = int(max_length)
        self.entail_index = entail_index
        self._tokenizer: Any = None
        self._model: Any = None
        self._available: Optional[bool] = None
        self._extra_labels: Dict[int, str] = {}

    @property
    def available(self) -> bool:
        if self._available is None:
            from pathlib import Path

            self._available = bool(self.model_dir) and Path(self.model_dir).is_dir() and Path(
                self.model_dir, "config.json"
            ).is_file()
        return bool(self._available)

    def _read_label_mapping(self) -> Dict[int, str]:
        """ModelScope 的 StructBERT 把标签写在 label_mapping.json 里（中文），
        不是 config.id2label。读不到就返回空。"""
        import json
        from pathlib import Path

        target = Path(self.model_dir) / "label_mapping.json"
        if not target.is_file():
            return {}
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}
        return {int(index): str(label) for label, index in raw.items()}

    def _load_structbert(self) -> Any:
        """手工加载 StructBERT：权重前缀是 `encoder.`，BertForSequenceClassification
        期望 `bert.`。直接上 Auto 会静默随机初始化 encoder（只 warning 不报错），
        所以这里重映射并校验 missing 列表——有实质缺失就拒绝加载。"""
        import torch
        from pathlib import Path
        from transformers import BertConfig, BertForSequenceClassification

        mapping = self._read_label_mapping()
        num_labels = max(mapping) + 1 if mapping else 3
        config = BertConfig.from_pretrained(self.model_dir, num_labels=num_labels)

        weight_file = Path(self.model_dir) / "pytorch_model.bin"
        if not weight_file.is_file():
            raise NLIUnavailable(f"缺权重文件：{weight_file}")
        state = torch.load(weight_file, map_location="cpu", weights_only=True)
        remapped = {
            ("bert." + key[len("encoder."):] if key.startswith("encoder.") else key): value
            for key, value in state.items()
        }
        model = BertForSequenceClassification(config)
        missing, _ = model.load_state_dict(remapped, strict=False)
        real_missing = [name for name in missing if "position_ids" not in name]
        if real_missing:
            raise NLIUnavailable(f"StructBERT 权重不完整：{real_missing[:5]}")
        if mapping:
            self._extra_labels = mapping
        return model

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        if not self.available:
            raise NLIUnavailable(
                f"NLI 模型未就绪：设置 {self.ENV_MODEL_DIR} 或传入 model_dir"
            )
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:  # pragma: no cover - 依赖缺失路径
            raise NLIUnavailable("缺 transformers：python -m pip install transformers") from exc

        # 不用 AutoConfig：ModelScope 导出的 config.json 没有 model_type，
        # AutoConfig 会直接抛「Unrecognized model」。这里读原始 JSON 判前缀。
        import json
        from pathlib import Path

        config_path = Path(self.model_dir) / "config.json"
        try:
            raw_config = json.loads(config_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise NLIUnavailable(f"读不到模型配置：{exc}") from exc

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        except (ValueError, OSError, ImportError):
            # BertTokenizer 走 vocab.txt，不依赖 sentencepiece
            from transformers import BertTokenizer

            self._tokenizer = BertTokenizer.from_pretrained(self.model_dir)

        if str(raw_config.get("base_model_prefix", "")) == "encoder":
            self._model = self._load_structbert()
        else:
            from transformers import AutoModelForSequenceClassification

            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self._model.eval()

    def _entail_index(self) -> int:
        if self.entail_index is not None:
            return int(self.entail_index)
        candidates: Dict[int, str] = {}
        labels = getattr(getattr(self._model, "config", None), "id2label", None) or {}
        candidates.update({int(index): str(label) for index, label in labels.items()})
        candidates.update(getattr(self, "_extra_labels", {}) or {})
        for index, label in candidates.items():
            text = str(label).lower()
            if "entail" in text or "蕴涵" in text or "蕴含" in text:
                return int(index)
        raise NLIUnavailable(
            f"模型标签里找不到蕴含类（{candidates}）；"
            "请显式传 entail_index（StructBERT 中文 NLI 用 1，MNLI 系用 2）"
        )

    def score(self, claim: str, evidence: str) -> float:
        claim = str(claim or "").strip()
        evidence = str(evidence or "").strip()
        # 原文照抄不该占用 NLI 的判断力：实测完全相同的句子只给 0.87–0.89，
        # 会被阈值判成不支持。子串命中同理（claim 是 evidence 里的一句）。
        # 放在加载之前——纯字符串判断不需要模型。
        if claim and (claim == evidence or claim in evidence):
            return 1.0
        self._ensure_loaded()
        import torch

        encoded = self._tokenizer(
            evidence, claim, return_tensors="pt", truncation=True, max_length=self.max_length
        )
        with torch.no_grad():
            logits = self._model(**encoded).logits[0]
        probs = torch.softmax(logits, dim=-1)
        return float(probs[self._entail_index()])


def build_support_scorer(config: Any, contexts: Sequence[str]) -> Any:
    """按配置选接地打分器；NLI 不可用时降级到 IDF 词法并留痕。

    配置：`grounded.nli=true` 且 `grounded.nli_model_dir` 指向权重目录。
    默认 false —— 接口接好但不启用，与 `features.llm` 同一纪律。
    """
    contexts = [str(item) for item in contexts]
    enabled = False
    model_dir = ""
    entail_index: Optional[int] = None
    # 注意顺序：dict 也有 .get，必须先按 dict 处理，否则 "grounded.nli" 会被当成
    # 字面键查找，永远拿到默认值 False。
    if isinstance(config, dict):
        section = config.get("grounded") or {}
        enabled = bool(section.get("nli", False))
        model_dir = str(section.get("nli_model_dir", "") or "")
        if section.get("nli_entail_index") is not None:
            entail_index = int(section["nli_entail_index"])
    elif hasattr(config, "get"):
        enabled = bool(config.get("grounded.nli", False))
        model_dir = str(config.get("grounded.nli_model_dir", "") or "")
        raw_index = config.get("grounded.nli_entail_index", None)
        if raw_index is not None:
            entail_index = int(raw_index)

    lexical = IdfLexicalSupport(contexts)
    if not enabled:
        return lexical

    nli = NLISupport(model_dir, entail_index=entail_index)
    if nli.available:
        return nli
    # 降级要留痕：不能让人以为在跑 NLI
    lexical.degraded_from = "nli_unavailable"  # type: ignore[attr-defined]
    return lexical


@dataclass
class GroundedReport:
    citation_valid: bool = True
    citation_exists: bool = True
    support_rate: float = 0.0
    sentences: List[Dict[str, Any]] = field(default_factory=list)
    invalid_marks: List[int] = field(default_factory=list)
    missing_marks: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_valid": self.citation_valid,
            "citation_exists": self.citation_exists,
            "support_rate": round(self.support_rate, 4),
            "sentences": self.sentences,
            "invalid_marks": self.invalid_marks,
            "missing_marks": self.missing_marks,
        }


def split_sentences(text: str) -> List[str]:
    return [item.strip() for item in _SENT.findall(text or "") if item.strip()]


def check_grounding(
    output: str,
    contexts: Sequence[str],
    *,
    scorer: Any = None,
    threshold: float = 0.5,
    require_citation: bool = False,
) -> GroundedReport:
    """检查一段输出是否被 contexts 支持。

    ``contexts`` 是本次检索结果（顺序即引用编号 [1]..[n]）。
    有 [n] 标记时按标记取上下文；没有标记时用全部上下文兜底（可用 require_citation 拒绝）。
    """
    scorer = scorer or IdfLexicalSupport(contexts)
    contexts = [str(item) for item in contexts]
    report = GroundedReport()

    marks = [int(value) for value in _CITE.findall(output or "")]
    report.invalid_marks = [mark for mark in marks if mark < 1]
    report.missing_marks = [mark for mark in marks if mark > len(contexts)]
    report.citation_valid = not report.invalid_marks and not report.missing_marks
    report.citation_exists = bool(contexts) and not report.missing_marks

    if require_citation and not marks:
        report.citation_valid = False

    for sentence in split_sentences(output):
        body = _CITE.sub("", sentence).strip()
        if not body:
            continue
        cited = [int(value) for value in _CITE.findall(sentence)]
        usable = [contexts[index - 1] for index in cited if 1 <= index <= len(contexts)]
        evidence = "\n".join(usable) if usable else "\n".join(contexts)
        score = scorer.score(body, evidence) if evidence else 0.0
        report.sentences.append(
            {
                "text": body,
                "citations": cited,
                "score": round(score, 4),
                "supported": score >= threshold,
            }
        )

    if report.sentences:
        report.support_rate = sum(
            1 for item in report.sentences if item["supported"]
        ) / len(report.sentences)
    return report


class GroundedJudge(Judge):
    """把接地检查包装成 Judge：支持率不足即判 bad。"""

    name = "grounded"

    def __init__(
        self,
        *,
        scorer: Any = None,
        threshold: float = 0.5,
        min_support: float = 0.8,
        require_citation: bool = False,
    ) -> None:
        self.scorer = scorer
        self.threshold = float(threshold)
        self.min_support = float(min_support)
        self.require_citation = require_citation

    def judge(self, case: Any, output: str) -> JudgeVerdict:
        contexts = list(getattr(case, "context", []) or [])
        if not contexts:
            return JudgeVerdict("bad", 0.0, "缺少上下文，无法做接地检查")
        report = check_grounding(
            output,
            contexts,
            scorer=self.scorer,
            threshold=self.threshold,
            require_citation=self.require_citation,
        )
        ok = (
            report.citation_valid
            and report.citation_exists
            and report.support_rate >= self.min_support
        )
        reason = (
            f"support={report.support_rate:.2f} "
            f"valid={report.citation_valid} exists={report.citation_exists}"
        )
        return JudgeVerdict("good" if ok else "bad", report.support_rate, reason)


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney U；分数越高越可能是正类。"""
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    positives = sum(1 for _, label in pairs if label == 1)
    negatives = len(pairs) - positives
    if not positives or not negatives:
        return 0.5

    ranks: List[float] = [0.0] * len(pairs)
    index = 0
    while index < len(pairs):
        end = index
        while end + 1 < len(pairs) and pairs[end + 1][0] == pairs[index][0]:
            end += 1
        average = (index + end) / 2 + 1
        for position in range(index, end + 1):
            ranks[position] = average
        index = end + 1

    rank_sum = sum(rank for rank, (_, label) in zip(ranks, pairs) if label == 1)
    return round((rank_sum - positives * (positives + 1) / 2) / (positives * negatives), 4)


def best_threshold(
    scores: Sequence[float], labels: Sequence[int], *, steps: int = 41
) -> Tuple[float, float]:
    """扫阈值，返回 (最佳阈值, 对应 F1)。"""
    best = (0.5, 0.0)
    for step in range(steps):
        threshold = step / (steps - 1) if steps > 1 else 0.5
        tp = fp = fn = 0
        for score, label in zip(scores, labels):
            predicted = score >= threshold
            if predicted and label == 1:
                tp += 1
            elif predicted and label == 0:
                fp += 1
            elif not predicted and label == 1:
                fn += 1
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else 0.0
        if f1 > best[1]:
            best = (round(threshold, 3), round(f1, 4))
    return best


class CombinedSupport:
    """词法 + NLI 组合：硬信号优先，语义兜底。

    为什么不是二选一：实测两者能力互补——
    - 词法赢在可枚举的硬信号：数字/英文专名（critical_tokens）、限定词（hedges），
      overclaim 100% vs NLI 0%；
    - NLI 赢在语义：negation 80% vs 词法 0%。

    三种融合：
      min       取两者较低分——任一判不支持即不支持，最保守
      weighted  加权平均，可控偏向
      gate      词法判了硬否定（≤gate 阈值）就直接采信词法，否则取 min

    `reason` 是默认：只有 `hedge`（限定词被删）才采信词法。

    为什么不是 `critical`：实测 critical_tokens 规则在 NLI 面前是冗余的——
    entity 上词法 5/8 而 NLI 7/8，number 上打平。把 critical 也路由给词法
    会拖累 NLI 的正确判断。只有「删限定词」是 NLI 看不见的。

    取舍（如实）：reason 模式把困难子集从 12/17 提到 14/17，但整体
    AUC 0.9901 → 0.9780、F1 0.9550 → 0.9231。17 条里差 2 条不显著，
    而 F1 的退步是全局的——所以**不设为默认**，留给「宁可错杀」的场景。
    """

    name = "combined"

    def __init__(
        self,
        lexical: Any,
        nli: Any,
        *,
        mode: str = "reason",
        gate: float = 0.35,
        nli_weight: float = 0.5,
    ) -> None:
        self.lexical = lexical
        self.nli = nli
        self.mode = str(mode)
        self.gate = float(gate)
        self.nli_weight = float(nli_weight)

    def score(self, claim: str, evidence: str) -> float:
        explain = getattr(self.lexical, "explain", None)
        if callable(explain):
            lex, reason = explain(claim, evidence)
        else:
            lex, reason = float(self.lexical.score(claim, evidence)), "none"

        if self.mode == "reason":
            # 只有「限定词被删」才采信词法：这是 NLI 看不见的信号。
            # critical token 缺失交给 NLI（实测它判得更好），不要抢它的活。
            if reason == "hedge":
                return float(lex)
            return float(self.nli.score(claim, evidence))
        if self.mode == "gate" and lex <= self.gate:
            return float(lex)
        nli = float(self.nli.score(claim, evidence))
        if self.mode == "weighted":
            return self.nli_weight * nli + (1.0 - self.nli_weight) * lex
        return min(float(lex), nli)


__all__ = [
    "AttentionSupport",
    "CombinedSupport",
    "GroundedJudge",
    "GroundedReport",
    "IdfLexicalSupport",
    "LexicalSupport",
    "NLISupport",
    "NLIUnavailable",
    "best_threshold",
    "build_support_scorer",
    "check_grounding",
    "critical_tokens",
    "roc_auc",
    "split_sentences",
]
