"""HF 本地权重 provider：加载 HuggingFace 格式模型目录（transformers 为可选依赖）。

设计对齐项目原则：

- **零硬依赖**：``transformers``/``torch`` 缺失时 ``available()`` 仍按目录有效性判定，
  ``chat()`` 抛 ``ProviderError`` 并给出可执行的补救提示，不会让 ``create()`` 起不来；
- **不烤盘符**：``model_dir`` 来自配置或环境变量 ``PEASY_HF_MODEL_DIR``，代码不写本机路径；
- **能力面诚实**：不提供 embed / rerank / tools，``capabilities`` 如实上报；
- **流式**：优先 ``TextIteratorStreamer``（transformers >= 4.26），缺失时退化为
  单段伪流式，不假装逐 token；
- **Base / Instruct 分开对待**：Instruct 走 chat template；Base 权重即使带
  ``chat_template`` 也不是对话模型，套模板会生成乱文（本机 Qwen2.5-0.5B 实测），
  ``prompt_mode=plain`` 时只把最后一条 user 内容当续写前缀。

典型用途：加载 ModelScope/HuggingFace 下载到本地的模型目录
（如 Qwen2.5-0.5B-Instruct 快照：``config.json`` + ``model.safetensors`` + tokenizer），
或通过 ``repo`` 从本地缓存自动解析就绪快照。

配置示例（config v2 ``models.providers.<name>``）::

    {
      "type": "hf_local",
      "enabled": true,
      "model_dir": "（本地 HF 模型目录；也可用环境变量 PEASY_HF_MODEL_DIR）",
      "repo": "（可选，缓存里的 repo id；model_dir 为空时自动解析）",
      "prompt_mode": "auto",
      "device": "auto",
      "dtype": "auto",
      "max_new_tokens": 256,
      "trust_remote_code": false
    }
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Iterator, Sequence

from ...kernel.errors import ProviderError
from ..base import ModelCaps
from ..types import ChatDelta, ChatRequest, ChatResponse, Message, Usage
from ..usage import cost_of

ENV_MODEL_DIR = "PEASY_HF_MODEL_DIR"

_DTYPE_MAP = {
    "bfloat16": "bfloat16",
    "float16": "float16",
    "float32": "float32",
}


def truncate_at_stop(text: str, stops: Sequence[str] | None) -> tuple[str, bool]:
    """在首个 stop 串处截断生成文本；返回（截断后文本，是否命中 stop）。"""
    if not stops:
        return text, False
    cut_at: int | None = None
    for stop in stops:
        if not stop:
            continue
        pos = text.find(stop)
        if pos != -1 and (cut_at is None or pos < cut_at):
            cut_at = pos
    if cut_at is None:
        return text, False
    return text[:cut_at], True


class HFLocalProvider:
    name = "hf_local"

    def __init__(self, config: dict | None = None) -> None:
        self.config = dict(config or {})
        self.model_dir = str(
            self.config.get("model_dir") or os.environ.get(ENV_MODEL_DIR) or ""
        ).strip()
        # model_dir 未给时，尝试用 repo 从本地缓存解析（HF / ModelScope 双来源）
        self.repo = str(self.config.get("repo") or "").strip()
        if not self.model_dir and self.repo:
            from ..cache import resolve_cached_model

            found = resolve_cached_model(self.repo, kind="causal_lm")
            if found is not None:
                self.model_dir = str(found)
        self.prompt_mode = str(self.config.get("prompt_mode", "auto")).lower()
        if self.prompt_mode not in ("auto", "chat", "plain"):
            self.prompt_mode = "auto"
        self.device = str(self.config.get("device", "auto")).lower()
        self.dtype_name = str(self.config.get("dtype", "auto")).lower()
        self.max_new_tokens = int(self.config.get("max_new_tokens", 256))
        self.trust_remote_code = bool(self.config.get("trust_remote_code", False))
        self._model: Any = None
        self._tokenizer: Any = None
        self._context_window = 0
        self._loaded = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ #
    # 目录有效性（不做重导入，保持 available() 便宜）
    # ------------------------------------------------------------------ #
    def available(self) -> bool:
        return bool(self.model_dir) and (Path(self.model_dir) / "config.json").is_file()

    def capabilities(self) -> ModelCaps:
        context = self._context_window
        if not context and self.available():
            context = self._read_context_window()
        return ModelCaps(
            context_window=context,
            tools=False,
            streaming=True,
            json_schema=False,
            embeddings=False,
            rerank=False,
        )

    def _read_context_window(self) -> int:
        try:
            cfg = json.loads((Path(self.model_dir) / "config.json").read_text(encoding="utf-8"))
            return int(cfg.get("max_position_embeddings", 0) or 0)
        except (OSError, ValueError):
            return 0

    # ------------------------------------------------------------------ #
    # 惰性加载：首次 chat/stream 才 import transformers
    # ------------------------------------------------------------------ #
    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            if not self.available():
                hint = (
                    f"配置 models.providers.*.model_dir 或环境变量 {ENV_MODEL_DIR}；"
                    "也可填 repo（从本地 HF/ModelScope 缓存自动解析）"
                )
                raise ProviderError(
                    f"hf_local 未就绪：model_dir 未配置或目录缺 config.json（{hint}）",
                    details={"model_dir": self.model_dir or None, "repo": self.repo or None},
                )
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise ProviderError(
                    f"hf_local 需要可选依赖 transformers+torch（当前缺失：{exc.name}）；"
                    "安装：pip install 'peasy-ai[hf]'"
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code
            )
            dtype = getattr(torch, _DTYPE_MAP[self.dtype_name]) if self.dtype_name in _DTYPE_MAP else None
            model = self._from_pretrained(AutoModelForCausalLM, dtype)
            if self.device in ("cuda", "auto") and torch.cuda.is_available():
                model = model.to("cuda")
            self._tokenizer = tokenizer
            self._model = model
            self._context_window = self._read_context_window()
            self._loaded = True

    def _from_pretrained(self, cls: Any, dtype: Any) -> Any:
        """transformers 5.x 用 ``dtype``，4.x 只认 ``torch_dtype``。

        ``from_pretrained`` 多为 ``**kwargs`` 形态，签名探测不可靠：
        先按新参数 ``dtype`` 调，``TypeError``（旧版不认识该参数）再回退 ``torch_dtype``。
        """
        try:
            return cls.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code, dtype=dtype
            )
        except TypeError:
            return cls.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code, torch_dtype=dtype
            )

    # ------------------------------------------------------------------ #
    # prompt 组装与采样参数
    # ------------------------------------------------------------------ #
    def _build_prompt(self, messages: list[Message]) -> str:
        assert self._tokenizer is not None
        chats = [
            {"role": m.role, "content": m.content}
            for m in messages
            if m.role in ("system", "user", "assistant")
        ]
        if self.prompt_mode == "plain":
            # Base 权重不是对话模型：即使 tokenizer 带 chat_template，套模板也会
            # 生成「继续出题」式乱文。只取最后一条 user 内容当续写前缀。
            for m in reversed(messages):
                if m.role == "user":
                    return m.content
            return ""
        try:
            return self._tokenizer.apply_chat_template(
                chats, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            # 无 chat template 的裸底座：退化为逐行拼接
            return "\n".join(f"{m.role}: {m.content}" for m in messages) + "\nassistant:"

    def _sample_kwargs(self, req: ChatRequest) -> dict:
        kwargs: dict[str, Any] = {
            "max_new_tokens": req.max_tokens or self.max_new_tokens,
        }
        temperature = req.temperature if req.temperature is not None else 0.7
        if temperature and temperature > 0:
            kwargs.update(
                do_sample=True,
                temperature=float(temperature),
                top_p=float(req.top_p) if req.top_p else 1.0,
            )
            top_k = self.config.get("top_k")
            if top_k:
                kwargs["top_k"] = int(top_k)
            rep = self.config.get("repetition_penalty")
            if rep:
                kwargs["repetition_penalty"] = float(rep)
        else:
            kwargs.update(do_sample=False)
        return kwargs

    # ------------------------------------------------------------------ #
    # 对话
    # ------------------------------------------------------------------ #
    def chat(self, req: ChatRequest) -> ChatResponse:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        import torch

        if req.seed is not None:
            torch.manual_seed(int(req.seed))
        prompt = self._build_prompt(req.messages)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        sample_kwargs = self._sample_kwargs(req)
        max_new = int(sample_kwargs["max_new_tokens"])
        with torch.no_grad():
            output = self._model.generate(**inputs, **sample_kwargs)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
        text, hit_stop = truncate_at_stop(text, req.stop)
        usage = Usage(
            prompt_tokens=int(inputs["input_ids"].shape[1]),
            completion_tokens=int(new_tokens.shape[0]),
        )
        usage.cost = cost_of(usage, self.config)
        finish = "length" if new_tokens.shape[0] >= max_new and not hit_stop else "stop"
        return ChatResponse(
            message=Message(role="assistant", content=text),
            usage=usage,
            model=str(self.config.get("model") or Path(self.model_dir).name),
            finish_reason=finish,
            raw={"provider": self.name, "model_dir": self.model_dir},
        )

    def stream(self, req: ChatRequest) -> Iterator[ChatDelta]:
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        import torch

        if req.seed is not None:
            torch.manual_seed(int(req.seed))
        try:
            from transformers import TextIteratorStreamer
        except ImportError:
            # 旧版 transformers：退化为单段伪流式（如实上报 finish）
            response = self.chat(req)
            yield ChatDelta(content=response.message.content, finish_reason="stop")
            return
        prompt = self._build_prompt(req.messages)
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        streamer = TextIteratorStreamer(
            self._tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        kwargs = dict(inputs, **self._sample_kwargs(req))
        kwargs["streamer"] = streamer
        thread = threading.Thread(target=self._model.generate, kwargs=kwargs, daemon=True)
        thread.start()
        emitted = False
        try:
            for piece in streamer:
                if piece:
                    emitted = True
                    yield ChatDelta(content=piece)
        finally:
            thread.join(timeout=10)
        if not emitted:
            yield ChatDelta(content="", finish_reason="stop")

    # ------------------------------------------------------------------ #
    # 不提供的能力：如实拒绝
    # ------------------------------------------------------------------ #
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        raise ProviderError("hf_local 是生成式底座，不提供嵌入；嵌入用 openai_compat / ollama 端点")

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        raise ProviderError("hf_local 不提供重排")

    def __repr__(self) -> str:
        state = "loaded" if self._loaded else ("ready" if self.available() else "unconfigured")
        label = Path(self.model_dir).name if self.model_dir else "-"
        return f"<HFLocalProvider dir={label} {state}>"


__all__ = ["HFLocalProvider", "ENV_MODEL_DIR", "truncate_at_stop"]
