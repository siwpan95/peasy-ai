"""接地判定的契约测试：分数单调性、引用校验、阈值口径。"""
from __future__ import annotations

import pytest

from easy_ai.evaluation.grounded import (
    AttentionSupport,
    GroundedJudge,
    IdfLexicalSupport,
    LexicalSupport,
    NLISupport,
    NLIUnavailable,
    best_threshold,
    build_support_scorer,
    check_grounding,
    roc_auc,
    split_sentences,
)


class _Case:
    def __init__(self, context):
        self.context = context


def test_lexical_scores_identical_text_high():
    assert LexicalSupport().score("北京是首都", "北京是中国的首都") > 0.8


def test_lexical_scores_unrelated_text_zero():
    assert LexicalSupport().score("量子纠缠实验", "北京是中国的首都") == 0.0


def test_idf_penalises_missing_rare_token():
    corpus = ["GPT-3 包含 1750 亿参数。", "BERT 使用 Encoder。", "LoRA 是低秩分解。"]
    scorer = IdfLexicalSupport(corpus)
    same = scorer.score("GPT-3 包含 1750 亿参数", "GPT-3 包含 1750 亿参数。")
    changed = scorer.score("GPT-3 包含 175 亿参数", "GPT-3 包含 1750 亿参数。")
    assert same > changed


def test_attention_prefers_matching_evidence():
    corpus = ["北京是中国的首都。", "上海是中国的城市。"]
    scorer = AttentionSupport(IdfLexicalSupport(corpus))
    near = scorer.score("北京是首都", "北京是中国的首都。")
    far = scorer.score("北京是首都", "上海是中国的城市。")
    assert near > far


def test_attention_never_exceeds_one():
    scorer = AttentionSupport(IdfLexicalSupport(["北京是首都"]))
    score = scorer.score("北京是首都", "北京是首都")
    assert 0.0 <= score <= 1.0


def test_split_sentences():
    assert split_sentences("第一句。第二句！第三句？") == ["第一句。", "第二句！", "第三句？"]


def test_grounding_support_and_citation_valid():
    report = check_grounding("北京是中国的首都[1]。", ["北京是中国的首都。"])
    assert report.citation_valid is True
    assert report.citation_exists is True
    assert report.support_rate == 1.0


def test_grounding_flags_missing_citation():
    report = check_grounding("结论如下[3]。", ["只有一条上下文。"])
    assert report.missing_marks == [3]
    assert report.citation_valid is False
    assert report.citation_exists is False


def test_grounding_without_context_has_zero_support():
    report = check_grounding("北京是首都。", [])
    assert report.support_rate == 0.0
    assert report.citation_exists is False


def test_require_citation_rejects_uncited_output():
    report = check_grounding("北京是首都。", ["北京是首都。"], require_citation=True)
    assert report.citation_valid is False


def test_grounded_judge_rejects_missing_context():
    verdict = GroundedJudge().judge(_Case([]), "北京是首都。")
    assert verdict.label == "bad"
    assert "缺少上下文" in verdict.reason


def test_grounded_judge_accepts_supported_sentence():
    verdict = GroundedJudge().judge(_Case(["北京是中国的首都。"]), "北京是中国的首都[1]。")
    assert verdict.label == "good"


def test_grounded_judge_rejects_unsupported_number():
    verdict = GroundedJudge().judge(_Case(["GPT-3 包含 1750 亿参数。"]), "GPT-3 包含 175 亿参数[1]。")
    assert verdict.label == "bad"


def test_roc_auc_perfect_and_reversed():
    assert roc_auc([0.9, 0.1], [1, 0]) == 1.0
    assert roc_auc([0.1, 0.9], [1, 0]) == 0.0


def test_roc_auc_ties_are_half():
    assert roc_auc([0.5, 0.5], [1, 0]) == 0.5


def test_best_threshold_returns_highest_f1():
    threshold, f1 = best_threshold([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
    assert f1 == 1.0
    assert 0.2 < threshold <= 0.8


def test_hedge_penalises_dropped_qualifier():
    """删掉「约」把「约降为四分之一」变成「降为四分之一」——事实被加强。"""
    corpus = ["显存占用约降为四分之一。"]
    scorer = IdfLexicalSupport(corpus)
    same = scorer.score("显存占用约降为四分之一。", "显存占用约降为四分之一。")
    dropped = scorer.score("显存占用降为四分之一。", "显存占用约降为四分之一。")
    assert same > dropped


def test_hedge_keeps_synonym_qualifier():
    """「可以 → 能够」是同义替换，不该被判成删限定词。"""
    scorer = IdfLexicalSupport(["检索增强可以降低幻觉。"])
    rewritten = scorer.score("检索增强能够降低幻觉。", "检索增强可以降低幻觉。")
    dropped = scorer.score("检索增强降低幻觉。", "检索增强可以降低幻觉。")
    assert rewritten > dropped


def test_hedge_off_restores_plain_score():
    corpus = ["显存占用约降为四分之一。"]
    on = IdfLexicalSupport(corpus)
    off = IdfLexicalSupport(corpus, hedge_penalty=1.0)
    assert off.score("显存占用降为四分之一。", "显存占用约降为四分之一。") > on.score(
        "显存占用降为四分之一。", "显存占用约降为四分之一。"
    )


def test_hedge_excludes_yueshu():
    """「约」在「约束」里不是限定词，不能误伤。"""
    from easy_ai.evaluation.grounded import hedges

    assert "约" not in hedges("系统约束了输出长度")
    assert "约" in hedges("显存占用约降为四分之一")


class _FakeNLI:
    """固定分数的假 NLI，用来验证路由逻辑，不依赖模型权重。"""

    def __init__(self, value: float) -> None:
        self.value = value
        self.calls = 0

    def score(self, claim: str, evidence: str) -> float:
        self.calls += 1
        return self.value


def test_combined_routes_hedge_to_lexical():
    """限定词被删 → 采信词法（NLI 在这类上给高分，会放过过度断言）。"""
    from easy_ai.evaluation.grounded import CombinedSupport

    lexical = IdfLexicalSupport(["显存占用约降为四分之一。"])
    nli = _FakeNLI(0.95)
    combined = CombinedSupport(lexical, nli)
    score = combined.score("显存占用降为四分之一。", "显存占用约降为四分之一。")
    assert score < 0.5
    assert nli.calls == 0  # 硬规则命中，不劳 NLI


def test_combined_routes_critical_token_to_nli():
    """关键 token 缺失不抢 NLI 的活——实测 NLI 在 entity 上判得更准。"""
    from easy_ai.evaluation.grounded import CombinedSupport

    lexical = IdfLexicalSupport(["BERT 使用 Encoder 结构。"])
    nli = _FakeNLI(0.9)
    combined = CombinedSupport(lexical, nli)
    score = combined.score("GPT 使用 Encoder 结构。", "BERT 使用 Encoder 结构。")
    assert score == 0.9
    assert nli.calls == 1


def test_combined_passes_plain_text_to_nli():
    from easy_ai.evaluation.grounded import CombinedSupport

    lexical = IdfLexicalSupport(["北京是中国的首都。"])
    nli = _FakeNLI(0.8)
    combined = CombinedSupport(lexical, nli)
    assert combined.score("北京是首都。", "北京是中国的首都。") == 0.8
    assert nli.calls == 1


def test_explain_reports_reason():
    lexical = IdfLexicalSupport(["显存占用约降为四分之一。"])
    _, reason = lexical.explain("显存占用降为四分之一。", "显存占用约降为四分之一。")
    assert reason == "hedge"
    _, plain = lexical.explain("北京是首都。", "北京是中国的首都。")
    assert plain == "none"


def test_nli_unavailable_without_model_dir():
    scorer = NLISupport("")
    assert scorer.available is False
    with pytest.raises(NLIUnavailable):
        scorer.score("北京是首都", "北京是中国的首都")


def test_nli_score_raises_instead_of_returning_zero(tmp_path):
    """不可用时必须抛错，不能返回 0——0 会被上游判成「不支持」，是静默错答案。"""
    scorer = NLISupport(str(tmp_path))  # 目录存在但没有 config.json
    assert scorer.available is False
    with pytest.raises(NLIUnavailable):
        scorer.score("a", "b")


def test_build_support_scorer_defaults_to_lexical():
    scorer = build_support_scorer({}, ["北京是中国的首都。"])
    assert isinstance(scorer, IdfLexicalSupport)
    assert not hasattr(scorer, "degraded_from")


def test_build_support_scorer_degrades_with_a_trace():
    """开了 NLI 但权重缺失：降级到词法，并在对象上留痕。"""
    scorer = build_support_scorer({"grounded": {"nli": True, "nli_model_dir": ""}}, ["证据"])
    assert isinstance(scorer, IdfLexicalSupport)
    assert getattr(scorer, "degraded_from", "") == "nli_unavailable"


def test_build_support_scorer_returns_nli_when_model_present(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    scorer = build_support_scorer(
        {"grounded": {"nli": True, "nli_model_dir": str(tmp_path)}}, ["证据"]
    )
    assert isinstance(scorer, NLISupport)
    assert scorer.available is True


def test_nli_short_circuits_identical_text():
    """原文照抄直接判支持，且不依赖模型是否加载。"""
    scorer = NLISupport("")  # 没有模型目录
    assert scorer.score("北京是首都", "北京是首都") == 1.0
    # 真子串（claim 是 evidence 里的一句）也短路
    assert scorer.score("北京是首都。", "他说，北京是首都。") == 1.0
    # 空 claim 不短路，走正常路径时会因无模型而报错
    with pytest.raises(NLIUnavailable):
        scorer.score("", "任意")


def test_nli_entail_index_explicit_wins():
    """StructBERT 中文 NLI 的 entailment 是 1，MNLI 是 2——必须能显式指定。"""
    assert NLISupport("", entail_index=1)._entail_index() == 1


def test_nli_entail_index_reads_id2label():
    import types

    scorer = NLISupport("")
    scorer._model = types.SimpleNamespace(
        config=types.SimpleNamespace(
            id2label={0: "contradiction", 1: "entailment", 2: "neutral"}
        )
    )
    assert scorer._entail_index() == 1


def test_nli_entail_index_raises_when_unlabeled():
    """认不出来就报错，不猜——猜错会拿 neutral 的概率当蕴含，指标全错但不报错。"""
    import types

    scorer = NLISupport("")
    scorer._model = types.SimpleNamespace(
        config=types.SimpleNamespace(id2label={0: "LABEL_0", 1: "LABEL_1", 2: "LABEL_2"})
    )
    with pytest.raises(NLIUnavailable):
        scorer._entail_index()
