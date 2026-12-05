"""三项文档明列缺口的回归测试：vocab 断言 / 续训 checkpoint / ln(V) 判据。

对应 ai-dacao `docs/PEASY-对照-2026-12-05.md` §四「该补」1–3。
"""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

from easy_ai.quality.tokenizer import TokenizerError, TokenizerSpec  # noqa: E402
from easy_ai.packs.quality.neural import MiniMLP  # noqa: E402


class TestVocabSizeAssertion(unittest.TestCase):
    def test_spec_roundtrip_and_mismatch(self):
        spec = TokenizerSpec(kind="file", path="vocab.txt", sha256="0" * 64, vocab_size=100)
        restored = TokenizerSpec.from_dict(spec.to_dict())
        self.assertEqual(restored.vocab_size, 100)
        restored.assert_compatible(TokenizerSpec(kind="file", vocab_size=100))

    def test_mismatch_rejected(self):
        spec = TokenizerSpec(kind="file", vocab_size=100)
        with self.assertRaises(TokenizerError):
            spec.assert_compatible(TokenizerSpec(kind="file", vocab_size=200))

    def test_char_without_size_is_not_false_positive(self):
        TokenizerSpec(kind="char").assert_compatible(TokenizerSpec(kind="char", vocab_size=9))
        TokenizerSpec(kind="char", vocab_size=9).assert_compatible(TokenizerSpec(kind="char"))

    def test_invalid_size_rejected(self):
        with self.assertRaises(TokenizerError):
            TokenizerSpec.from_dict({"kind": "char", "vocab_size": -1})


@unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
class TestCheckpointAndLnV(unittest.TestCase):
    def test_fit_exposes_checkpoint_and_lnv(self):
        import numpy as np
        model = MiniMLP(input_dim=16, hidden_dims=[8], num_classes=2, dropout=0.0,
                        rng=np.random.RandomState(0))
        X = np.random.RandomState(1).rand(20, 16)
        y = np.eye(2)[np.arange(20) % 2]
        history = model.fit(X, y, epochs=2, lr=0.01, verbose=False)
        self.assertIn("checkpoint", history)
        self.assertIsNotNone(history["checkpoint"]["rng_state"])
        self.assertEqual(history["checkpoint"]["epoch"], 2)
        self.assertIsInstance(history["ln_v"], float)
        self.assertGreater(history["ln_v"], 0)
        self.assertIn("learned", history)

    def test_resume_from_checkpoint_is_deterministic(self):
        import numpy as np
        X = np.random.RandomState(1).rand(20, 16)
        y = np.eye(2)[np.arange(20) % 2]
        full = MiniMLP(input_dim=16, hidden_dims=[8], num_classes=2, dropout=0.1,
                       rng=np.random.RandomState(0))
        full.fit(X, y, epochs=4, lr=0.01, verbose=False)

        first_two = MiniMLP(input_dim=16, hidden_dims=[8], num_classes=2, dropout=0.1,
                            rng=np.random.RandomState(0))
        partial = first_two.fit(X, y, epochs=2, lr=0.01, verbose=False)

        # 续训必须在**同一个带权重的模型对象**上继续（权重本来就在 pkl 里），
        # 只恢复 rng_state + epoch 即可；新建随机模型不可能复现。
        resumed = first_two
        resumed.fit(X, y, epochs=4, lr=0.01, verbose=False, resume=partial["checkpoint"])

        for left, right in zip(full.layers, resumed.layers):
            np.testing.assert_allclose(left.W, right.W, rtol=1e-12, atol=1e-12)


@unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
class TestFacadeTrainingMeta(unittest.TestCase):
    def setUp(self):
        from easy_ai.quality.facade import QualityService
        self.root = Path(tempfile.mkdtemp(prefix="quality-gaps-"))
        self.service = QualityService(model_dir=str(self.root / "models"))

    def test_train_writes_checkpoint_and_lnv_to_meta(self):
        dataset = self.root / "train.jsonl"
        rows = [
            {"text": "他推开门，屋檐还在滴水。", "label": "good", "split": "train"},
            {"text": "她把旧车票放回口袋，站台一寸寸退远。", "label": "good", "split": "train"},
            {"text": "我们需要拉齐颗粒度，打通底层逻辑，形成闭环。", "label": "bad", "split": "train"},
            {"text": "今天天气不错。今天天气不错。今天天气不错。", "label": "bad", "split": "train"},
            {"text": "他沿着河走，鞋底沾了泥。", "label": "good", "split": "test"},
            {"text": "他他他走进屋里屋里。", "label": "bad", "split": "test"},
        ]
        dataset.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
        self.service.train(str(dataset), {"epochs": 3, "modes": ["char"]})
        meta = json.loads((self.root / "models" / "meta.json").read_text(encoding="utf-8"))
        self.assertIn("checkpoint", meta)
        self.assertIsNotNone(meta["checkpoint"])
        self.assertIsInstance(meta.get("ln_v"), float)
        self.assertIn("learned", meta)


if __name__ == "__main__":
    unittest.main()
