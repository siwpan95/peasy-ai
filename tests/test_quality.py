"""质量服务：契约校验、tokenizer spec、manifest、facade、训练、桥接（local/stdio）、CLI。

重点不是「能跑」，而是三条不变量：
1. 同一输入同一模型 → **完全相同的输出**（跨进程也相同）；
2. 进程内与桥接的响应结构、异常类型一致；
3. 契约校验能拦住方法名拼错、必填参数缺失、互斥参数同时给。
"""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easy_ai.kernel import Config
from easy_ai.kernel.errors import FeatureDisabled
from easy_ai.quality import (
    CONTRACT,
    MANIFEST_SCHEMA,
    BridgeClient,
    BridgeServer,
    LocalTransport,
    NoModelError,
    QualityError,
    QualityService,
    StdioTransport,
    TokenizerError,
    TokenizerSpec,
    contract_dict,
    load_tokenizer,
    method_names,
    sha256_file,
    validate_request,
    validate_response,
)
from easy_ai.quality.manifest import ModelManifest

HAS_NUMPY = importlib.util.find_spec("numpy") is not None

GOOD = [
    "春天来了，院子里的玉兰开得很安静。风一过，花瓣落在石阶上。",
    "他把旧收音机拆开，擦掉旋钮里的灰，声音忽然清楚了。",
    "雨停之后，巷口的积水映着灯，卖面的摊子收了伞。",
    "她在笔记本上写下三个词：慢一点、看清楚、别急。",
    "老屋的窗框有些歪，光从缝里斜着进来，照见桌上的茶杯。",
    "凌晨四点的码头，船还没靠岸，渔工们靠在栏杆上抽烟。",
]
BAD = [
    "春天院子玉兰开安静风过花瓣落石阶春天院子玉兰开安静风过花瓣落石阶",
    "他把旧收音机拆开擦掉旋钮里的灰声音忽然清楚了像有人从很远的地方走回来",
    "雨停之后巷口积水映着灯卖面摊子收了伞热气还悬在空气里雨停之后巷口积水",
    "她在笔记本上写下三个词慢一点看清楚别急然后笔盖上出门她在笔记本上写下",
    "老屋窗框有些歪光从缝里斜着进来照见桌上缺口茶杯老屋窗框有些歪光从缝里",
    "凌晨四点码头船还没靠岸渔工们靠在栏杆上抽最后一支烟凌晨四点码头船还没",
]


def _write_dataset(path: Path) -> Path:
    rows = [{"text": text, "label": "good"} for text in GOOD] + [
        {"text": text, "label": "bad"} for text in BAD
    ]
    rows += [{"text": text + "。", "label": "good"} for text in GOOD[:2]]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return path


class ContractTests(unittest.TestCase):
    def test_method_set(self):
        self.assertEqual(
            method_names(), ["classify", "manifest", "review", "route", "select", "train"]
        )
        payload = contract_dict()
        self.assertEqual(payload["contract"], CONTRACT)
        self.assertEqual(len(payload["methods"]), 6)

    def test_request_validation(self):
        self.assertEqual(validate_request("classify", {"text": "x"}), [])
        self.assertTrue(validate_request("classify", {})[0].startswith("classify 缺少"))
        self.assertIn("未知方法", validate_request("classifyy", {})[0])
        self.assertTrue(validate_request("review", {})[0].startswith("review 需要"))
        self.assertTrue(validate_request("review", {"rows": [{"text": "x"}], "path": "a"})[0].startswith("review 需要"))

    def test_schema_file_matches_code(self):
        """schema/quality.contract.json 必须与代码里的方法表一致，否则外部调用方会照着旧文件写。"""
        path = Path(__file__).resolve().parents[1] / "schema" / "quality.contract.json"
        self.assertTrue(path.is_file())
        on_disk = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(on_disk, contract_dict())

    def test_prefix_and_response(self):
        self.assertEqual(validate_request("peasy.quality.classify", {"text": "x"}), [])
        self.assertEqual(validate_response("classify", {"label": "good", "confidence": 1, "model_version": "v"}), [])
        self.assertTrue(validate_response("classify", {"label": "good"})[0].startswith("classify 响应缺少"))


class TokenizerTests(unittest.TestCase):
    def test_char_is_stable(self):
        tokenizer = load_tokenizer(TokenizerSpec(kind="char"))
        self.assertEqual(tokenizer("ab"), tokenizer("ab"))
        self.assertEqual(tokenizer("A"), [65])

    def test_file_vocab_and_hash(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        vocab = Path(tmp.name) / "vocab.txt"
        vocab.write_text("你\n好\n世\n界\n", encoding="utf-8")
        spec = TokenizerSpec(kind="file", path=str(vocab), sha256=sha256_file(vocab))
        tokenizer = load_tokenizer(spec)
        self.assertEqual(tokenizer("你好"), [1, 2])
        self.assertEqual(tokenizer("你X"), [1, 0])

        bad = TokenizerSpec(kind="file", path=str(vocab), sha256="0" * 64)
        with self.assertRaises(TokenizerError):
            load_tokenizer(bad)

    def test_hf_bpe_uses_merges(self):
        """hf 必须真的按 merges 合并；缺 merges 时只能退化成字符级。"""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "tokenizer.json"
        # 最小词表：a / b / ab / Ġ(空格) / Ġa，merges 只有一条 "a b"
        target.write_text(json.dumps({
            "model": {
                "type": "BPE",
                "vocab": {"a": 0, "b": 1, "ab": 2, "Ġ": 3, "Ġa": 4, "abĠ": 5},
                "merges": ["a b", "ab Ġ"],
            }
        }), encoding="utf-8")

        spec = TokenizerSpec(kind="hf", path=str(target), sha256=sha256_file(target))
        tokenizer = load_tokenizer(spec)
        # "ab" 按 merges 合并成单个 token
        self.assertEqual(tokenizer("ab"), [2])
        # 尾随空格不产生 token（切分正则的 `[^\s]` 不含空白，与 paixu 行为一致；
        # 这是词表与切分规则的共同约定，不是漏合并）
        self.assertEqual(tokenizer("ab "), [2])
        self.assertEqual(tokenizer("aab"), [0, 2])
        # 同一文本两次编码必须一致（lru_cache 不能引入跨调用差异）
        self.assertEqual(tokenizer("aab"), tokenizer("aab"))

    def test_hf_decodes_added_tokens(self):
        """added_tokens（<|endoftext|> 等）不在 model.vocab 里，但 decode 必须认识它。

        不加的话：训练跑完 10 分钟、采样到 eos 再还原时 IndexError，
        或者把 <|endoftext|> 当正文拼进输出。
        """
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "tokenizer.json"
        target.write_text(json.dumps({
            "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []},
            "added_tokens": [
                {"id": 2, "content": "<|endoftext|>", "special": True},
            ],
        }), encoding="utf-8")

        tokenizer = load_tokenizer(TokenizerSpec(kind="hf", path=str(target)))
        self.assertEqual(sorted(tokenizer.specials), [2])
        # eos 不参与文本还原
        self.assertEqual(tokenizer.decode([0, 1, 2]), "ab")
        # 越界 id 不抛错（采样时可能出现）
        self.assertEqual(tokenizer.decode([999, 2]), "")

    def test_hf_rejects_non_hf_json(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "bad.json"
        target.write_text(json.dumps({"tokenizer": {"tokens": ["a"]}}), encoding="utf-8")
        with self.assertRaises(TokenizerError):
            load_tokenizer(TokenizerSpec(kind="hf", path=str(target)))

    def test_plugin_kinds_fail_loudly(self):
        for kind in ("hf", "custom"):
            with self.assertRaises(TokenizerError):
                load_tokenizer(TokenizerSpec(kind=kind, name="deepseek"))

    def test_invalid_kind(self):
        with self.assertRaises(TokenizerError):
            TokenizerSpec(kind="magic").validate()


class ManifestTests(unittest.TestCase):
    def test_from_meta_and_roundtrip(self):
        meta = {
            "version": "20261204-1",
            "label_mode": "quality",
            "test_accuracy": 0.9,
            "val_accuracy": 0.92,
            "samples": 30,
            "dataset_sha256": "abc",
            "sha256": "def",
            "labels": ["good", "bad"],
        }
        manifest = ModelManifest.from_meta(meta, tokenizer={"kind": "char"})
        self.assertEqual(manifest.model_version, "20261204-1")
        self.assertEqual(manifest.metrics["test_accuracy"], 0.9)
        self.assertEqual(manifest.dataset_sha256, "abc")

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = manifest.save(Path(tmp.name) / "manifest.json")
        restored = ModelManifest.load(path)
        self.assertEqual(restored.to_dict(), manifest.to_dict())

    def test_schema_mismatch(self):
        with self.assertRaises(QualityError):
            ModelManifest.from_dict({"schema": "peasy.quality.manifest/v9"})
        self.assertEqual(ModelManifest.from_dict({}).schema, MANIFEST_SCHEMA)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.service = QualityService(model_dir=str(self.root / "models"))

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_model_is_explicit(self):
        self.assertFalse(self.service.available)
        with self.assertRaises(NoModelError):
            self.service.classify("x")
        # 无模型时 route 不抛错：规则拒绝 + 升级人工，是明确可用的降级路径
        decision = self.service.route(GOOD[0])
        self.assertEqual(decision["action"], "escalate")
        self.assertEqual(decision["backend"], "peasy")
        result = self.service.review(rows=[{"text": "x"}])
        self.assertEqual(result["skipped"], "no_model")
        self.assertEqual(result["samples"], 1)
        selected = self.service.select(str(self.root), str(self.root / "out"))
        self.assertEqual(selected["selected"], 0)

    def test_manifest_shape_matches_contract(self):
        payload = self.service.manifest()
        self.assertEqual(validate_response("manifest", payload), [])
        self.assertEqual(payload["label_mode"], "quality")

    @unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
    def test_train_promotes_and_is_deterministic(self):
        dataset = _write_dataset(self.root / "train.jsonl")
        first = self.service.train(str(dataset), {"epochs": 3, "modes": ["char"]})
        self.assertTrue(first["promoted"])
        self.assertEqual(validate_response("train", first), [])
        self.assertTrue(first["version"])
        self.assertEqual(first["manifest"]["dataset_sha256"], sha256_file(dataset))

        text = GOOD[0]
        one = self.service.classify(text)
        two = self.service.classify(text)
        self.assertEqual(one, two, "同一输入必须得到完全相同的结果")
        self.assertEqual(validate_response("classify", one), [])

        route = self.service.route(text)
        self.assertEqual(validate_response("route", route), [])
        self.assertIn(route["action"], ("fast_accept", "review", "escalate", "reject"))

        review = self.service.review(rows=[{"text": t} for t in GOOD + BAD], per_item=True)
        self.assertEqual(review["samples"], len(GOOD) + len(BAD))
        self.assertIn("counts", review)
        self.assertEqual(validate_response("review", review), [])

        out = self.root / "selected"
        selected = self.service.select(str(self.root), str(out))
        self.assertEqual(validate_response("select", selected), [])
        self.assertTrue((out / "selected.jsonl").is_file())

    @unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
    def test_second_train_with_worse_test_does_not_promote(self):
        dataset = _write_dataset(self.root / "train.jsonl")
        first = self.service.train(str(dataset), {"epochs": 4, "modes": ["char"]})
        self.assertTrue(first["promoted"])
        version = first["version"]

        # 人为把基线测试精度抬高，模拟「新模型更差」
        meta_path = self.root / "models" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["test_accuracy"] = 1.01
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

        second = self.service.train(str(dataset), {"epochs": 2, "modes": ["char"]})
        self.assertFalse(second["promoted"])
        # 不晋升时仍然落了候选：version 是产物版本，active_version 才是现役
        self.assertNotEqual(second["version"], version)
        self.assertEqual(second["active_version"], version)

    @unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
    def test_promote_never_keeps_current_and_promote_switches_it(self):
        """promote=never：候选落 versions/，current 不动；promote(version) 才切换。"""
        from easy_ai.packs.quality.model_store import load_meta, promote

        dataset = _write_dataset(self.root / "train.jsonl")
        # 先训一次建立现役，否则 load_meta 为 None
        first = self.service.train(str(dataset), {"epochs": 2, "modes": ["char"]})
        before = first["version"]

        result = self.service.train(
            str(dataset), {"epochs": 3, "modes": ["char"], "promote": "never"})
        self.assertFalse(result["promoted"])
        self.assertEqual(result["active_version"], before)
        self.assertNotEqual(result["version"], before)
        self.assertEqual(load_meta(self.root / "models")["version"], before)

        switched = promote(self.root / "models", result["version"])
        self.assertEqual(switched["version"], result["version"])
        self.assertEqual(load_meta(self.root / "models")["version"], result["version"])

    def test_review_missing_path_is_loud(self):
        with self.assertRaises(QualityError):
            self.service.review(path=str(self.root / "missing"))


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config = Config.load(
            overrides={"quality": {"model_dir": str(self.root / "models")}, "runtime": {"data_dir": str(self.root / ".peasy")}}
        )
        self.service = QualityService.from_config(self.config)

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_transport_matches_service(self):
        server = BridgeServer(self.service)
        self.assertEqual(server.dispatch("manifest", {}), self.service.manifest())

        client = BridgeClient(LocalTransport(self.service))
        with self.assertRaises(NoModelError):
            client.classify("x")
        self.assertEqual(client.review(rows=[{"text": "x"}])["skipped"], "no_model")

    def test_server_rejects_bad_requests(self):
        server = BridgeServer(self.service)
        response = server.handle({"jsonrpc": "2.0", "id": 1, "method": "peasy.quality.nope"})
        self.assertEqual(response["error"]["code"], -32000)
        self.assertEqual(response["error"]["data"]["code"], "QUALITY_ERROR")

        response = server.handle({"jsonrpc": "2.0", "id": 2, "method": "classify", "params": {}})
        self.assertIn("缺少必填参数", response["error"]["message"])

        self.assertIsNone(server.handle({"jsonrpc": "2.0", "method": "classify"}))
        bad = server.handle({"id": 3})
        self.assertEqual(bad["error"]["code"], -32600)

    @unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
    def test_stdio_bridge_matches_in_process(self):
        dataset = _write_dataset(self.root / "train.jsonl")
        self.service.train(str(dataset), {"epochs": 3, "modes": ["char"]})
        text = GOOD[1]
        local = self.service.classify(text)

        config_path = self.root / "c.json"
        config_path.write_text(
            json.dumps({"quality": {"model_dir": str(self.root / "models")}}), encoding="utf-8"
        )
        transport = StdioTransport(
            [sys.executable, "-m", "easy_ai", "quality", "serve", "--config", str(config_path)],
            env={"PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")},
            timeout_s=60,
        )
        client = BridgeClient(transport)
        try:
            remote = client.classify(text)
            self.assertEqual(remote, local, "跨进程必须与进程内完全一致")
            self.assertEqual(client.route(text)["label"], local["label"])
            self.assertEqual(client.manifest()["model_version"], local["model_version"])
        finally:
            client.close()


class CliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.config_path = self.root / "c.json"
        self.config_path.write_text(
            json.dumps({"quality": {"model_dir": str(self.root / "models")}}), encoding="utf-8"
        )
        self.dataset = _write_dataset(self.root / "train.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, argv):
        import argparse

        from easy_ai.interfaces.cli import add_subparsers, dispatch

        parser = argparse.ArgumentParser(prog="peasy-ai")
        add_subparsers(parser.add_subparsers(dest="command"))
        args = parser.parse_args(argv)
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            dispatch(args)
        return buffer.getvalue()

    def test_contract_and_manifest(self):
        payload = json.loads(self._run(["quality", "contract"]))
        self.assertEqual(payload["contract"], CONTRACT)
        manifest = json.loads(self._run(["quality", "manifest", "--config", str(self.config_path)]))
        self.assertIn("model_version", manifest)

    def test_no_model_exit_code(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(
                ["quality", "classify", "--text", "x", "--config", str(self.config_path)]
            )
        self.assertEqual(ctx.exception.code, 1)

    @unittest.skipUnless(HAS_NUMPY, "训练需要 numpy")
    def test_train_then_classify(self):
        trained = json.loads(
            self._run(
                [
                    "quality",
                    "train",
                    "--dataset",
                    str(self.dataset),
                    "--epochs",
                    "3",
                    "--modes",
                    "char",
                    "--config",
                    str(self.config_path),
                ]
            )
        )
        self.assertTrue(trained["promoted"])
        result = json.loads(
            self._run(
                [
                    "quality",
                    "classify",
                    "--text",
                    GOOD[0],
                    "--config",
                    str(self.config_path),
                ]
            )
        )
        self.assertIn(result["label"], ("good", "bad"))
        self.assertEqual(result["model_version"], trained["version"])

    def test_unknown_subcommand(self):
        with self.assertRaises(SystemExit) as ctx:
            self._run(["quality"])
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
