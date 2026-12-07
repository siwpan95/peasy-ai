"""ICL 示例槽位的契约测试：拼接顺序、格式兼容、选择器行为。"""
from __future__ import annotations

import pytest

from easy_ai.ai.examples import relevance, select, similarity, stats
from easy_ai.ai.llm_responder import LLMBackedResponder, _as_pair
from easy_ai.models.types import ChatResponse, Message


class _Router:
    """记录请求的假 router；不依赖任何 provider。"""

    def __init__(self) -> None:
        self.requests = []

    def chat(self, request):
        self.requests.append(request)
        return ChatResponse(message=Message(role="assistant", content="ok"))


def test_as_pair_accepts_dict_and_tuple():
    assert _as_pair({"user": "问", "assistant": "答"}) == ("问", "答")
    assert _as_pair({"input": "问", "output": "答"}) == ("问", "答")
    assert _as_pair(("问", "答")) == ("问", "答")
    assert _as_pair(["问", "答"]) == ("问", "答")


def test_as_pair_rejects_incomplete():
    assert _as_pair({"user": "问"}) is None
    assert _as_pair(("问",)) is None
    assert _as_pair({"user": "", "assistant": "答"}) is None
    assert _as_pair(42) is None


def test_respond_orders_system_memory_examples_history_query():
    router = _Router()
    responder = LLMBackedResponder(
        router=router, system_prompt="SYS", examples=[("示范问", "示范答")]
    )
    responder.respond("本轮问题", memory_block="记忆块")
    messages = router.requests[0].messages
    assert [m.role for m in messages] == ["system", "system", "user", "assistant", "user"]
    assert messages[0].content == "SYS"
    assert messages[1].content == "记忆块"
    assert messages[2].content == "示范问"
    assert messages[3].content == "示范答"
    assert messages[4].content == "本轮问题"


def test_respond_without_examples_keeps_old_shape():
    router = _Router()
    LLMBackedResponder(router=router, system_prompt="SYS").respond("问题")
    assert [m.role for m in router.requests[0].messages] == ["system", "user"]


def test_call_level_examples_override_instance():
    router = _Router()
    responder = LLMBackedResponder(router=router, examples=[("实例问", "实例答")])
    responder.respond("问题", examples=[("调用问", "调用答")])
    contents = [m.content for m in router.requests[0].messages]
    assert "调用问" in contents
    assert "实例问" not in contents


def test_malformed_example_is_skipped_not_half_inserted():
    router = _Router()
    responder = LLMBackedResponder(router=router, examples=[{"user": "只有问"}, ("问", "答")])
    responder.respond("问题")
    contents = [m.content for m in router.requests[0].messages]
    assert "只有问" not in contents
    assert "问" in contents and "答" in contents


def test_select_prefers_relevant_example():
    pool = [
        {"user": "把这段话翻译成英文", "assistant": "..."},
        {"user": "算一下 17 乘 23", "assistant": "..."},
        {"user": "总结这篇论文", "assistant": "..."},
    ]
    picked = select("翻译这句话", pool, k=1)
    assert picked[0]["user"] == "把这段话翻译成英文"


def test_select_returns_empty_for_empty_pool():
    assert select("问题", [], k=3) == []
    assert select("问题", [("问", "答")], k=0) == []


def test_select_caps_at_pool_size():
    pool = [("问1", "答1"), ("问2", "答2")]
    assert len(select("问题", pool, k=10)) == 2


def test_mmr_avoids_near_duplicates():
    """knn 会把两条几乎相同的示例都选上；MMR 应该换成一条有区分度的。

    注意 MMR 不会为了多样性去选「完全无关」的示例——那类样本相关性本来就是 0，
    减去 0 惩罚仍是 0，硬塞进来只会污染 prompt。
    """
    pool = [
        {"id": "a", "user": "翻译这段中文到英文"},
        {"id": "b", "user": "翻译这段中文到英文"},
        {"id": "c", "user": "把这段中文翻译成英文"},
    ]
    knn = [item["id"] for item in select("翻译这段中文", pool, k=2, mode="knn")]
    mmr = [
        item["id"]
        for item in select("翻译这段中文", pool, k=2, mode="mmr", diversity=1.0)
    ]
    assert knn == ["a", "b"]
    assert "c" in mmr


def test_stats_reports_homogeneity():
    pool = [("翻译这段中文", "a"), ("翻译这段中文", "b")]
    info = stats(pool)
    assert info["count"] == 2
    assert info["mean_similarity"] == 1.0
    assert stats([])["count"] == 0


def test_similarity_and_relevance_range():
    assert 0.0 <= similarity("北京是首都", "上海是城市") <= 1.0
    assert relevance("北京", "北京是中国的首都") > 0.5
    assert relevance("", "任意") == 0.0
