"""hf_local provider：注册、配置解析、目录有效性、缺依赖降级、stop 截断。"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import ProviderError
from easy_ai.models import ChatRequest, Message
from easy_ai.models.providers import create_provider
from easy_ai.models.providers.hf_local import ENV_MODEL_DIR, HFLocalProvider, truncate_at_stop
from easy_ai.models.providers import PROVIDERS


def _make_model_dir(tmp: str) -> str:
    root = Path(tmp) / "qwen-mini"
    root.mkdir()
    (root / "config.json").write_text(
        '{"model_type":"qwen2","max_position_embeddings":32768}', encoding="utf-8"
    )
    return str(root)


class TestRegistration(unittest.TestCase):
    def test_registered(self):
        self.assertIn("hf_local", PROVIDERS)
        self.assertIs(PROVIDERS["hf_local"], HFLocalProvider)

    def test_create_provider(self):
        provider = create_provider("hf_local", {})
        self.assertIsInstance(provider, HFLocalProvider)

    def test_unknown_type_lists_hf_local(self):
        with self.assertRaises(Exception) as ctx:
            create_provider("no_such", {})
        self.assertIn("hf_local", str(ctx.exception))


class TestConfig(unittest.TestCase):
    def test_model_dir_from_config(self):
        provider = create_provider("hf_local", {"model_dir": "/tmp/any"})
        self.assertEqual(provider.model_dir, "/tmp/any")

    def test_model_dir_from_env(self):
        old = ENV_MODEL_DIR in __import__("os").environ
        import os

        saved = os.environ.get(ENV_MODEL_DIR)
        try:
            os.environ[ENV_MODEL_DIR] = "/tmp/from-env"
            provider = create_provider("hf_local", {})
            self.assertEqual(provider.model_dir, "/tmp/from-env")
        finally:
            if old and saved is not None:
                os.environ[ENV_MODEL_DIR] = saved
            else:
                os.environ.pop(ENV_MODEL_DIR, None)

    def test_defaults(self):
        provider = create_provider("hf_local", {})
        self.assertEqual(provider.device, "auto")
        self.assertEqual(provider.dtype_name, "auto")
        self.assertEqual(provider.max_new_tokens, 256)
        self.assertFalse(provider.trust_remote_code)


class TestAvailability(unittest.TestCase):
    def test_unconfigured_not_available(self):
        provider = create_provider("hf_local", {})
        self.assertFalse(provider.available())

    def test_dir_without_config_not_available(self):
        with tempfile.TemporaryDirectory() as tmp:
            provider = create_provider("hf_local", {"model_dir": tmp})
            self.assertFalse(provider.available())

    def test_valid_dir_available_and_context_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _make_model_dir(tmp)
            provider = create_provider("hf_local", {"model_dir": model_dir})
            self.assertTrue(provider.available())
            caps = provider.capabilities()
            self.assertEqual(caps.context_window, 32768)
            self.assertFalse(caps.tools)
            self.assertFalse(caps.embeddings)

    def test_chat_without_transformers_raises_with_hint(self):
        """缺 transformers 时 chat 报 ProviderError 并指向安装命令（本测试环境无 transformers）。"""
        try:
            import transformers  # noqa: F401

            self.skipTest("环境装了 transformers，降级路径不可测")
        except ImportError:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _make_model_dir(tmp)
            provider = create_provider("hf_local", {"model_dir": model_dir})
            req = ChatRequest(messages=[Message(role="user", content="你好")])
            with self.assertRaises(ProviderError) as ctx:
                provider.chat(req)
            self.assertIn("peasy-ai[hf]", str(ctx.exception))

    def test_chat_unconfigured_raises(self):
        provider = create_provider("hf_local", {})
        req = ChatRequest(messages=[Message(role="user", content="你好")])
        with self.assertRaises(ProviderError):
            provider.chat(req)

    def test_embed_rerank_refused(self):
        provider = create_provider("hf_local", {})
        with self.assertRaises(ProviderError):
            provider.embed(["a"])
        with self.assertRaises(ProviderError):
            provider.rerank("q", ["d"])

    def test_mode_invalid_raises(self):
        """mode 只认 chat/embed/rerank（2026-12-06 A2 改造）。"""
        with self.assertRaises(ProviderError):
            create_provider("hf_local", {"mode": "magic"})

    def test_caps_follow_mode(self):
        """caps 按 mode 如实上报：chat 无 embed/rerank；embed/rerank 各自只开自家位。"""
        caps_chat = create_provider("hf_local", {"mode": "chat"}).capabilities()
        self.assertFalse(caps_chat.embeddings)
        self.assertFalse(caps_chat.rerank)
        self.assertTrue(caps_chat.streaming)
        caps_embed = create_provider("hf_local", {"mode": "embed"}).capabilities()
        self.assertTrue(caps_embed.embeddings)
        self.assertFalse(caps_embed.rerank)
        self.assertFalse(caps_embed.streaming)
        caps_rerank = create_provider("hf_local", {"mode": "rerank"}).capabilities()
        self.assertTrue(caps_rerank.rerank)
        self.assertFalse(caps_rerank.embeddings)

    def test_embed_mode_still_refused_without_deps(self):
        """embed 模式缺 transformers 时同样 ProviderError + 安装提示（降级语义一致）。"""
        try:
            import transformers  # noqa: F401

            self.skipTest("环境装了 transformers，降级路径不可测")
        except ImportError:
            pass
        with tempfile.TemporaryDirectory() as tmp:
            model_dir = _make_model_dir(tmp)
            provider = create_provider("hf_local", {"mode": "embed", "model_dir": model_dir})
            self.assertTrue(provider.capabilities().embeddings)
            with self.assertRaises(ProviderError) as ctx:
                provider.embed(["hello"])
            self.assertIn("peasy-ai[hf]", str(ctx.exception))


class TestDtypeParamFallback(unittest.TestCase):
    """_from_pretrained 的 dtype/torch_dtype 参数回退（transformers 4.x/5.x 兼容）。"""

    @staticmethod
    def _factory(accepts):
        class _Factory:
            calls = []

            @classmethod
            def from_pretrained(cls, path, trust_remote_code=False, **kwargs):
                if "dtype" in kwargs and "dtype" not in accepts:
                    raise TypeError("unexpected keyword argument 'dtype'")
                _Factory.calls.append(kwargs)
                return "model"
        return _Factory

    def test_new_transformers_uses_dtype(self):
        provider = HFLocalProvider({"model_dir": "/tmp/x"})
        factory = self._factory(accepts={"dtype"})
        self.assertEqual(provider._from_pretrained(factory, None), "model")
        self.assertIn("dtype", factory.calls[0])
        self.assertNotIn("torch_dtype", factory.calls[0])

    def test_old_transformers_falls_back(self):
        provider = HFLocalProvider({"model_dir": "/tmp/x"})
        factory = self._factory(accepts={"torch_dtype"})
        self.assertEqual(provider._from_pretrained(factory, None), "model")
        self.assertEqual(factory.calls, [{"torch_dtype": None}])


class TestPromptMode(unittest.TestCase):
    """Base / Instruct 分流：plain 只取最后 user 内容，chat 走模板。"""

    def test_default_is_auto(self):
        provider = create_provider("hf_local", {})
        self.assertEqual(provider.prompt_mode, "auto")

    def test_invalid_mode_falls_back_to_auto(self):
        provider = create_provider("hf_local", {"prompt_mode": "no_such"})
        self.assertEqual(provider.prompt_mode, "auto")

    def _provider_with_fake_tokenizer(self, mode):
        provider = HFLocalProvider({"model_dir": "/tmp/x", "prompt_mode": mode})

        class _Tok:
            def apply_chat_template(self, chats, tokenize=False, add_generation_prompt=True):
                return "<|im_start|>" + chats[-1]["content"]

        provider._tokenizer = _Tok()
        return provider

    def test_plain_uses_last_user_content_only(self):
        provider = self._provider_with_fake_tokenizer("plain")
        req = ChatRequest(messages=[
            Message(role="system", content="规则"),
            Message(role="user", content="1+1="),
            Message(role="assistant", content="2"),
            Message(role="user", content="2+2="),
        ])
        self.assertEqual(provider._build_prompt(req.messages), "2+2=")

    def test_chat_still_uses_template(self):
        provider = self._provider_with_fake_tokenizer("chat")
        req = ChatRequest(messages=[Message(role="user", content="hi")])
        self.assertEqual(provider._build_prompt(req.messages), "<|im_start|>hi")

    def test_plain_no_user_message(self):
        provider = self._provider_with_fake_tokenizer("plain")
        self.assertEqual(provider._build_prompt([Message(role="system", content="x")]), "")


class TestRepoResolution(unittest.TestCase):
    def test_repo_from_cache_when_no_model_dir(self):
        import os
        import tempfile

        from easy_ai.models.cache import ENV_HF_HOME

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp) / "models--acme--TinyLM" / "snapshots" / "r1"
            snap.mkdir(parents=True)
            (snap / "config.json").write_text('{"model_type":"qwen2"}', encoding="utf-8")
            (snap / "tokenizer.json").write_text("{}", encoding="utf-8")
            (snap / "model.safetensors").write_bytes(b"x" * 32)
            saved = os.environ.get(ENV_HF_HOME)
            os.environ[ENV_HF_HOME] = tmp
            try:
                provider = create_provider("hf_local", {"repo": "acme/TinyLM"})
                self.assertEqual(provider.model_dir, str(snap))
                self.assertTrue(provider.available())
            finally:
                if saved is None:
                    os.environ.pop(ENV_HF_HOME, None)
                else:
                    os.environ[ENV_HF_HOME] = saved

    def test_missing_repo_stays_unconfigured(self):
        import os
        import tempfile

        from easy_ai.models.cache import ENV_HF_HOME

        saved = os.environ.get(ENV_HF_HOME)
        os.environ[ENV_HF_HOME] = tempfile.mkdtemp()
        try:
            provider = create_provider("hf_local", {"repo": "nobody/NoSuchModel"})
            self.assertEqual(provider.model_dir, "")
            self.assertFalse(provider.available())
        finally:
            if saved is None:
                os.environ.pop(ENV_HF_HOME, None)
            else:
                os.environ[ENV_HF_HOME] = saved


class TestTruncateAtStop(unittest.TestCase):
    def test_no_stops(self):
        text, hit = truncate_at_stop("abc", None)
        self.assertEqual((text, hit), ("abc", False))

    def test_cut_at_first_stop(self):
        text, hit = truncate_at_stop("答案。<|end|>后续", ["<|end|>"])
        self.assertEqual((text, hit), ("答案。", True))

    def test_earliest_stop_wins(self):
        text, hit = truncate_at_stop("xabbb", ["bbb", "ab"])
        self.assertEqual((text, hit), ("x", True))

    def test_miss(self):
        text, hit = truncate_at_stop("hello", ["bye"])
        self.assertEqual((text, hit), ("hello", False))


if __name__ == "__main__":
    unittest.main()
