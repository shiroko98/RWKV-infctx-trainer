import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
RWKV_V6_DIR = ROOT / "RWKV-v6"

if str(RWKV_V6_DIR) not in sys.path:
    sys.path.insert(0, str(RWKV_V6_DIR))


@pytest.fixture(autouse=True)
def _single_process_dataset_ops(monkeypatch):
    import src.data as data_module

    monkeypatch.setattr(data_module, "num_cpus", 1)
    monkeypatch.setattr(data_module, "num_workers", 0)
