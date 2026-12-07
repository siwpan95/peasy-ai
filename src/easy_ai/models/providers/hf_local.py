"""HF 本地权重 provider：加载 HuggingFace 格式模型目录（transformers 为可选依赖）。

设计对齐项目原则：

- **零硬依赖**：``transformers``/``torch`` 缺失时 ``available()`` 仍按目录有效性判定，
  ``chat()`` 抛 ``ProviderError`` 并给出可执行的补救提示，不会让 ``create()`` 起不来；
- **不烤盘符**：``model_dir`` 来自配置或环境变量 ``PEASY_HF_MODEL_DIR``，代码不写本机路径；
- **能力面诚实**：能力由 ``mode`` 决定并如实上报——``chat``（默认，生成式）、
  ``embed``（AutoModel + last-token 池化，对齐 Qwen3-Embedding 官方推理式）、
  ``rerank``（单塔 yes/no 打分，对齐 Qwen3-Reranker）；互不虚报；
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
      "mode": "chat",            // chat（默认）| embed | rerank
      "model_dir": "（本地 HF 模型目录；也可用环境变量 PEASY_HF_MODEL_DIR）",
      "repo": "（可选，缓存里的 repo id；model_dir 为空时自动解析）",
      "prompt_mode": "auto",
      "device": "auto",
      "dtype": "auto",
      "max_new_tokens": 256,
      "trust_remote_code": false
    }

embed 模式附加项：``task_instruction``（query 侧检索指令）、``embed_instruct_mode``
（``all``＝全部输入加前缀；``none``＝纯文档侧，默认 ``all``）、``max_length``（截断，默认 8192）。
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
        self.mode = str(self.config.get("mode", "chat")).lower()
        if self.mode not in ("chat", "embed", "rerank"):
            raise ProviderError(f"hf_local mode 只支持 chat/embed/rerank，收到：{self.mode}")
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
            streaming=self.mode == "chat",
            json_schema=False,
            embeddings=self.mode == "embed",
            rerank=self.mode == "rerank",
            # 真模型：chat 模式下 system 与多轮都进入 chat_template，
            # 是实测生效的（见 2026-12-07 的 4 条用例）。
            system_prompt=self.mode == "chat",
            multi_turn=self.mode == "chat",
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
                from transformers import AutoTokenizer
            except ImportError as exc:
                raise ProviderError(
                    f"hf_local 需要可选依赖 transformers+torch（当前缺失：{exc.name}）；"
                    "安装：pip install 'peasy-ai[hf]'"
                ) from exc
            tokenizer = AutoTokenizer.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code, padding_side="left"
            )
            dtype = getattr(torch, _DTYPE_MAP[self.dtype_name]) if self.dtype_name in _DTYPE_MAP else None
            if self.mode in ("chat", "rerank"):
                # chat 走 generate；rerank 用 CausalLM 的 LM head 取 yes/no token logits
                # （Qwen3-Reranker 是 causal 底座，AutoModel 无 logits 会 AttributeError）
                from transformers import AutoModelForCausalLM

                model = self._from_pretrained(AutoModelForCausalLM, dtype)
                if self.device in ("cuda", "auto") and torch.cuda.is_available():
                    model = model.to("cuda")
            else:
                # embed：AutoModel 取隐藏态（last_hidden_state），不做 generate
                from transformers import AutoModel

                model = self._from_pretrained(AutoModel, dtype)
                if self.device in ("cuda", "auto") and torch.cuda.is_available():
                    model = model.to("cuda")
            self._tokenizer = tokenizer
            self._model = model
            self._context_window = self._read_context_window()
            self._loaded = True

    def _load_kwargs(self) -> dict:
        """加载时可选的 from_pretrained 参数。

        ``device_map``：4bit 量化权重（bitsandbytes）需要它才能上 GPU；
        未配置时不传，保持旧行为（交给 transformers 默认）。
        ``use_kernels``：transformers 5.x 默认启用 kernels-community 的加速核，
        离线或未信任来源时会直接阻断加载；显式 false 可绕开。
        """
        extra: dict = {}
        device = self.config.get("device")
        if device:
            extra["device_map"] = device
        if self.config.get("use_kernels") is False:
            extra["use_kernels"] = False
        return extra

    def _from_pretrained(self, cls: Any, dtype: Any) -> Any:
        """transformers 5.x 用 ``dtype``，4.x 只认 ``torch_dtype``。

        ``from_pretrained`` 多为 ``**kwargs`` 形态，签名探测不可靠：
        先按新参数 ``dtype`` 调，``TypeError``（旧版不认识该参数）再回退 ``torch_dtype``。
        """
        extra = self._load_kwargs()
        try:
            return cls.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code, dtype=dtype, **extra
            )
        except TypeError:
            return cls.from_pretrained(
                self.model_dir, trust_remote_code=self.trust_remote_code, torch_dtype=dtype, **extra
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
    # 嵌入 / 重排（mode=embed / rerank 时启用；对齐 Qwen3 官方推理式）
    # ------------------------------------------------------------------ #
    def _apply_instruct(self, texts: Sequence[str]) -> list[str]:
        """query 侧检索指令前缀（Qwen3-Embedding 口径：query 加、doc 不加）。"""
        instruct = str(self.config.get("task_instruction", "") or "").strip()
        mode = str(self.config.get("embed_instruct_mode", "all")).lower()
        if not instruct or mode == "none":
            return list(texts)
        return [f"Instruct: {instruct}\nQuery:{t}" for t in texts]

    def _encode_padded(self, texts: Sequence[str], max_length: int) -> Any:
        """tokenize + 逐条 append EOS + pad（left），返回已到设备的 batch。

        EOS 是 Qwen3-Embedding last-token 池化的锚点，必须逐条追加（官方口径）。
        """
        import torch

        assert self._tokenizer is not None
        eos_id = self._tokenizer.eos_token_id
        batch = self._tokenizer(
            list(texts), padding=False, truncation=True, max_length=max_length
        )["input_ids"]
        for ids in batch:
            if eos_id is not None:
                ids.append(eos_id)
        padded = self._tokenizer.pad(
            {"input_ids": batch}, padding=True, return_tensors="pt"
        ).to(self._model.device)
        return padded

    def _last_hidden_pool(self, outputs: Any, attention_mask: Any) -> Any:
        """last-token 池化：left padding 直接取末位；right padding 按 mask 长度取。"""
        import torch

        hidden = outputs.last_hidden_state
        if bool((attention_mask[:, -1] == 1).all()):
            return hidden[:, -1]
        seq = attention_mask.sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), seq]

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if self.mode != "embed":
            raise ProviderError(
                "hf_local 此实例 mode=chat（生成式底座），不提供嵌入；"
                "配置 mode='embed' 的 provider 节点（如 Qwen3-Embedding-0.6B）"
            )
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        import torch
        import torch.nn.functional as F

        max_length = int(self.config.get("max_length", 8192))
        processed = self._apply_instruct(texts)
        padded = self._encode_padded(processed, max_length)
        with torch.no_grad():
            outputs = self._model(**padded)
        pooled = self._last_hidden_pool(outputs, padded["attention_mask"])
        vectors = F.normalize(pooled, p=2, dim=1)
        return [row.tolist() for row in vectors.cpu()]

    _RERANK_PREFIX = (
        "<|im_start|>system\nJudge whether the Document meets the requirements "
        "based on the Query and the Instruct provided. Note that the requirement "
        "can be reasonable. For example, the requirement can be about length, "
        "style, or any other requirements.\n<|im_end|>\n<|im_start|>user\n"
    )
    _RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def rerank(self, query: str, docs: Sequence[str]) -> list[float]:
        if self.mode != "rerank":
            raise ProviderError(
                "hf_local 此实例不提供重排；配置 mode='rerank' 的 provider 节点"
                "（如 Qwen3-Reranker-0.6B）"
            )
        self._ensure_loaded()
        assert self._tokenizer is not None and self._model is not None
        import torch

        max_length = int(self.config.get("max_length", 8192))
        instruct = str(self.config.get("task_instruction", "") or "").strip()
        pairs = []
        for doc in docs:
            q = f"<|im_start|>query\n{instruct}{query}<|im_end|>\n"
            d = f"<|im_start|>document\n{doc}<|im_end|>\n"
            pairs.append(self._RERANK_PREFIX + q + d + self._RERANK_SUFFIX)
        # 截断按 token 级做（超长 doc 从尾部丢，保 query 与模板完整）
        kept: list[list[int]] = []
        for text in pairs:
            ids = self._tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(ids) > max_length:
                ids = ids[: max_length - 8] + ids[-8:]
            kept.append(ids)
        padded = self._tokenizer.pad(
            {"input_ids": kept}, padding=True, return_tensors="pt"
        ).to(self._model.device)
        tok = self._tokenizer
        yes_id = tok.convert_tokens_to_ids("yes")
        no_id = tok.convert_tokens_to_ids("no")
        with torch.no_grad():
            logits = self._model(**padded).logits[:, -1, :]
        scores: list[float] = []
        for row in logits:
            pair = torch.tensor([float(row[no_id]), float(row[yes_id])])
            probs = torch.softmax(pair, dim=-1)
            scores.append(float(probs[1]))  # P(yes)
        return scores

    def __repr__(self) -> str:
        state = "loaded" if self._loaded else ("ready" if self.available() else "unconfigured")
        label = Path(self.model_dir).name if self.model_dir else "-"
        return f"<HFLocalProvider mode={self.mode} dir={label} {state}>"


__all__ = ["HFLocalProvider", "ENV_MODEL_DIR", "truncate_at_stop"]
