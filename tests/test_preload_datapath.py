import runpy
import sys
from pathlib import Path

import pytest
import yaml

import preload_datapath


def test_preload_main_requires_config_path(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["preload_datapath.py"])

    with pytest.raises(SystemExit) as excinfo:
        preload_datapath.main()

    assert excinfo.value.code == 1
    stderr = capsys.readouterr().out
    assert "No arguments supplied" in stderr
    assert "Usage: python3 preload_datapath.py <config.yaml>" in stderr


def test_preload_module_entrypoint_calls_freeze_support_and_prepare_data(tmp_path, monkeypatch):
    calls = {}

    class DummyDataModule:
        def __init__(self, **kwargs):
            calls["kwargs"] = kwargs

        def prepare_data(self):
            calls["prepare_data_called"] = True

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump({"data": {"tokenizer": "world", "skip_datapath_setup": True}}),
        encoding="utf-8",
    )

    monkeypatch.setattr("src.data.RWKVDataModule", DummyDataModule)
    monkeypatch.setattr("multiprocessing.freeze_support", lambda: calls.setdefault("freeze_support_called", True))
    monkeypatch.setattr(sys, "argv", ["preload_datapath.py", str(config_path)])

    runpy.run_module("preload_datapath", run_name="__main__")

    assert calls["freeze_support_called"] is True
    assert calls["prepare_data_called"] is True
    assert calls["kwargs"]["tokenizer"] == "world"
    assert calls["kwargs"]["skip_datapath_setup"] is False
