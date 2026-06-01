import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset, DatasetDict
import datasets.dataset_dict as dataset_dict_module

import src.data as data_module
from src.data import RWKVDataModule, dataloader_collator_fn, prepare_data_static
from src.dataflow.trie_tokenizer import TRIE_TOKENIZER


ROOT = Path(__file__).resolve().parents[1]
VOCAB_COMPAT = ROOT / "RWKV-v6" / "src" / "dataflow" / "rwkv_vocab_v20250609_compat.txt"
SKIP_DATA_PATH = ".//<#|=@%!$skip_datapath$!%@=|#>//."


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _compat_tokenizer():
    return TRIE_TOKENIZER(str(VOCAB_COMPAT), add_endoftext_token=False)


def _build_sender_dataset(tmp_path, rows, **overrides):
    source_root = tmp_path / "dataset-root"
    _write_jsonl(source_root / "nested" / "complex-instruct.jsonl", rows)

    return prepare_data_static(
        data_path=SKIP_DATA_PATH,
        source="json",
        source_data_dir=str(source_root),
        source_dataset_split="train",
        test_split=1,
        test_split_shuffle=False,
        tokenizer="world",
        world_add_endoftext_token=False,
        world_vocab_file="./rwkv_vocab_v20250609_compat.txt",
        world_endoftext_token_id=65532,
        conversation_format="sender",
        conversation_key="text",
        conversation_sender_key="role",
        conversation_sender_value_map={
            "system": "System",
            "user": "User",
            "assistant": "Assistant",
            "reviewer": "Reviewer",
        },
        conversation_input_key_map={"content": "<|im_start|>{sender}: "},
        conversation_sender_suffix={
            "system": "<|im_end|>\n",
            "user": "<|im_end|>\n",
            "assistant": "<|im_end|>\n",
            "reviewer": "<|im_end|>\n",
        },
        conversation_sender_mask={
            "system": False,
            "user": False,
            "assistant": True,
            "reviewer": True,
        },
        conversation_end_of_conversation="<|endoftext|>",
        **overrides,
    )


def test_sender_chatml_pipeline_builds_expected_text_and_mask(tmp_path):
    dataset = _build_sender_dataset(
        tmp_path,
        [
            {
                "text": [
                    {"role": "system", "content": "You are helpful."},
                    {"role": "user", "content": "hello"},
                    {"role": "assistant", "content": "hi"},
                ]
            },
            {
                "text": [
                    {"role": "user", "content": "holdout"},
                    {"role": "assistant", "content": "test"},
                ]
            },
        ],
    )

    row = dataset["train"][0]
    tokenizer = _compat_tokenizer()

    expected_text = (
        "<|im_start|>System: You are helpful.<|im_end|>\n"
        "<|im_start|>User: hello<|im_end|>\n"
        "<|im_start|>Assistant: hi<|im_end|>\n"
        "<|endoftext|>"
    )
    assert tokenizer.decode(row["input_ids"]) == expected_text

    expected_mask = []
    for piece, mask_value in [
        ("<|im_start|>System: ", 1),
        ("You are helpful.", 0),
        ("<|im_end|>\n", 1),
        ("<|im_start|>User: ", 1),
        ("hello", 0),
        ("<|im_end|>\n", 1),
        ("<|im_start|>Assistant: ", 1),
        ("hi", 1),
        ("<|im_end|>\n", 1),
        ("<|endoftext|>", 1),
    ]:
        expected_mask.extend([mask_value] * len(tokenizer.encode(piece)))

    assert row["attention_mask"] == expected_mask
    assert row["input_ids"][-1] == 65532
    assert row["attention_mask"][-1] == 1


def test_world_tokenizer_list_path_uses_vocab_and_eot_id(monkeypatch):
    calls = []

    class StopAfterMap(Exception):
        pass

    def fake_world_tokenizer_encode(text, **kwargs):
        calls.append((text, kwargs))
        return [len(text), kwargs["world_endoftext_token_id"]]

    dataset_dict = DatasetDict(
        {"train": Dataset.from_dict({"segments": [["hello", "world"]]})}
    )

    def stop_filter(*args, **kwargs):
        raise StopAfterMap

    monkeypatch.setattr(data_module, "load_dataset", lambda **kwargs: dataset_dict)
    monkeypatch.setattr(data_module, "world_tokenizer_encode", fake_world_tokenizer_encode)
    monkeypatch.setattr(dataset_dict_module.DatasetDict, "filter", stop_filter)

    with pytest.raises(StopAfterMap):
        prepare_data_static(
            data_path=SKIP_DATA_PATH,
            source="json",
            source_dataset_split="train",
            tokenizer="world",
            world_add_endoftext_token=False,
            world_vocab_file="./rwkv_vocab_v20250609_compat.txt",
            world_endoftext_token_id=65532,
            custom_text_key="segments",
        )

    assert calls[-2:] == [
        (
            "hello",
            {
                "world_add_endoftext_token": False,
                "world_vocab_file": "./rwkv_vocab_v20250609_compat.txt",
                "world_endoftext_token_id": 65532,
            },
        ),
        (
            "world",
            {
                "world_add_endoftext_token": False,
                "world_vocab_file": "./rwkv_vocab_v20250609_compat.txt",
                "world_endoftext_token_id": 65532,
            },
        ),
    ]


def test_rechunk_appends_missing_eot_without_duplicating_existing_eot(tmp_path):
    source_root = tmp_path / "rechunk-root"
    _write_jsonl(
        source_root / "nested" / "arbitrary-name.jsonl",
        [
            {"text": "AA BB"},
            {"text": "CC<|endoftext|>"},
            {"text": "DD EE"},
            {"text": "FF<|endoftext|>"},
        ],
    )

    dataset = prepare_data_static(
        data_path=SKIP_DATA_PATH,
        source="json",
        source_data_dir=str(source_root),
        source_dataset_split="train",
        test_split=1,
        test_split_shuffle=False,
        tokenizer="world",
        world_add_endoftext_token=False,
        world_vocab_file="./rwkv_vocab_v20250609_compat.txt",
        world_endoftext_token_id=65532,
        custom_text_key="text",
        min_token_size=1,
        text_rechunk_force=True,
        text_rechunk_size=5,
    )

    tokenizer = _compat_tokenizer()
    merged_text = "".join(
        tokenizer.decode(row["input_ids"])
        for split_name in ("train", "test")
        for row in dataset[split_name]
    )

    assert merged_text == "AA BB<|endoftext|>CC<|endoftext|>DD EE<|endoftext|>FF<|endoftext|>"
    assert merged_text.count("<|endoftext|>") == 4


@pytest.mark.parametrize(
    ("rows", "expected_text"),
    [
        (
            [
                {"text": "alpha<|endoftext|>"},
                {"text": "beta<|endoftext|>"},
                {"text": "holdout<|endoftext|>"},
            ],
            "alpha<|endoftext|>beta<|endoftext|>",
        ),
        (
            [
                {"text": "alpha beta"},
                {"text": "gamma<|endoftext|>"},
                {"text": "holdout<|endoftext|>"},
            ],
            "alpha beta<|endoftext|>gamma<|endoftext|>",
        ),
    ],
)
def test_packing_uses_single_eot_between_samples(tmp_path, rows, expected_text):
    source_root = tmp_path / "packing-root"
    _write_jsonl(source_root / "deep" / "weird-filename.jsonl", rows)

    dataset = prepare_data_static(
        data_path=SKIP_DATA_PATH,
        source="json",
        source_data_dir=str(source_root),
        source_dataset_split="train",
        test_split=1,
        test_split_shuffle=False,
        tokenizer="world",
        world_add_endoftext_token=False,
        world_vocab_file="./rwkv_vocab_v20250609_compat.txt",
        world_endoftext_token_id=65532,
        custom_text_key="text",
        text_rechunk_size=0,
        packing_enable=True,
        packing_in_sequence=True,
        packing_batchsize=64,
        packing_chunksize=64,
        packing_min_ctx_len=64,
    )

    assert len(dataset["train"]) == 1

    tokenizer = _compat_tokenizer()
    packed_text = tokenizer.decode(dataset["train"][0]["input_ids"])
    assert packed_text == expected_text
    assert packed_text.count("<|endoftext|>") == 2
    assert "<|endoftext|><|endoftext|>" not in packed_text


def test_dataloader_collator_uses_pad_token_id_and_zero_mask():
    batch = dataloader_collator_fn(
        [
            {
                "input_ids": torch.tensor([11, 12, 13], dtype=torch.long),
                "token_type_ids": torch.tensor([0, 0, 0], dtype=torch.long),
                "attention_mask": torch.tensor([1, 1, 1], dtype=torch.long),
            },
            {
                "input_ids": torch.tensor([21, 22, 23, 24], dtype=torch.long),
                "token_type_ids": torch.tensor([0, 0, 0, 0], dtype=torch.long),
                "attention_mask": torch.tensor([1, 1, 1, 1], dtype=torch.long),
            },
        ],
        length_multiple=4,
        pad_token_id=65532,
    )

    assert batch["input_ids"].shape == (2, 5)
    assert batch["input_ids"][0].tolist() == [11, 12, 13, 65532, 65532]
    assert batch["input_ids"][1].tolist() == [21, 22, 23, 24, 65532]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert batch["attention_mask"][1].tolist() == [1, 1, 1, 1, 0]
    assert batch["data_ctx_len"].tolist() == [3, 4]


def test_rwkv_data_module_passes_eot_id_to_train_and_val_collators(monkeypatch):
    class DummySampler:
        def __init__(self, dataset, shuffle, num_replicas, rank, drop_last):
            self.dataset = dataset
            self.shuffle = shuffle
            self.num_replicas = num_replicas
            self.rank = rank
            self.drop_last = drop_last
            self.epoch = None

        def set_epoch(self, epoch):
            self.epoch = epoch

    class DummyLoader:
        def __init__(self, dataset, **kwargs):
            self.dataset = dataset
            self.kwargs = kwargs

        def __iter__(self):
            yield self.kwargs["collate_fn"]([self.dataset[0], self.dataset[1]])

    records = [
        {
            "input_ids": torch.tensor([1, 2], dtype=torch.long),
            "token_type_ids": torch.tensor([0, 0], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1], dtype=torch.long),
        },
        {
            "input_ids": torch.tensor([3, 4, 5], dtype=torch.long),
            "token_type_ids": torch.tensor([0, 0, 0], dtype=torch.long),
            "attention_mask": torch.tensor([1, 1, 1], dtype=torch.long),
        },
    ]

    monkeypatch.setattr("src.data.DistributedSampler", DummySampler)
    monkeypatch.setattr("src.data.CheckPointResumeSafeDataLoader", DummyLoader)
    monkeypatch.setattr("src.data.DataLoader", DummyLoader)

    data_module = RWKVDataModule(
        skip_datapath_setup=True,
        world_endoftext_token_id=65532,
        dataloader_prefetch_factor=1,
    )
    data_module._loaded_dataset = {"train": records, "test": records}
    data_module.trainer = SimpleNamespace(
        world_size=1,
        global_rank=0,
        current_epoch=3,
        microbatch_size=2,
        model=SimpleNamespace(ctx_len=4),
    )

    train_loader = data_module.train_dataloader()
    train_batch = next(iter(train_loader))
    val_loader = data_module.val_dataloader()
    val_batch = next(iter(val_loader))

    assert train_loader.kwargs["collate_fn"]([records[0], records[1]])["input_ids"][0, -1].item() == 65532
    assert val_loader.kwargs["collate_fn"]([records[0], records[1]])["input_ids"][0, -1].item() == 65532
    assert train_batch["attention_mask"][0].tolist()[-2:] == [0, 0]
    assert val_batch["attention_mask"][0].tolist()[-2:] == [0, 0]
