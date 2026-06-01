import importlib
import sys
import types


def test_simple_rwkv_uses_compat_vocab_for_65536(monkeypatch):
    captured = {}

    fake_deepspeed = types.ModuleType("deepspeed")
    fake_deepspeed.checkpointing = types.SimpleNamespace(checkpoint=lambda *args, **kwargs: None)
    fake_deepspeed.runtime = types.SimpleNamespace(lr_schedules=types.ModuleType("deepspeed.runtime.lr_schedules"))
    fake_deepspeed_ops = types.ModuleType("deepspeed.ops")
    fake_deepspeed_ops_adam = types.ModuleType("deepspeed.ops.adam")
    fake_deepspeed_ops_adam.DeepSpeedCPUAdam = type("DeepSpeedCPUAdam", (), {})
    fake_deepspeed_ops_adam.FusedAdam = type("FusedAdam", (), {})

    monkeypatch.setitem(sys.modules, "deepspeed", fake_deepspeed)
    monkeypatch.setitem(sys.modules, "deepspeed.ops", fake_deepspeed_ops)
    monkeypatch.setitem(sys.modules, "deepspeed.ops.adam", fake_deepspeed_ops_adam)
    monkeypatch.setitem(sys.modules, "deepspeed.runtime", types.ModuleType("deepspeed.runtime"))
    monkeypatch.setitem(sys.modules, "deepspeed.runtime.lr_schedules", fake_deepspeed.runtime.lr_schedules)

    model_module = importlib.import_module("src.model")

    class FakeRWKV:
        def __init__(self, **kwargs):
            captured["model_config"] = kwargs
            self.vocab_size = 65536

        def to(self, device):
            captured["device"] = device
            return self

        def eval(self):
            captured["eval_called"] = True
            return self

    class FakeTokenizer:
        def __init__(self, path):
            captured["tokenizer_path"] = path

        def encode(self, text):
            return [1, 2, 3]

        def decode(self, tokens):
            return "decoded"

    monkeypatch.setattr(model_module, "RWKV", FakeRWKV)
    monkeypatch.setattr("src.dataflow.trie_tokenizer.MT_TRIE_TOKENIZER", FakeTokenizer)

    simple = model_module.SimpleRWKV("fake-model.pth", device="cpu")

    assert simple.worldTokenizer is not None
    assert captured["device"] == "cpu"
    assert captured["eval_called"] is True
    assert captured["tokenizer_path"].endswith("rwkv_vocab_v20250609_compat.txt")
