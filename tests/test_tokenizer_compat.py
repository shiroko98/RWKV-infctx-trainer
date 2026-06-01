from pathlib import Path

from src.dataflow.trie_tokenizer import TRIE_TOKENIZER, get_world_tokenizer


ROOT = Path(__file__).resolve().parents[1]
VOCAB_COMPAT = ROOT / "RWKV-v6" / "src" / "dataflow" / "rwkv_vocab_v20250609_compat.txt"


def test_compat_vocab_has_expected_special_tokens():
    tokenizer = TRIE_TOKENIZER(str(VOCAB_COMPAT), add_endoftext_token=False)

    assert tokenizer.token2idx[b"<|im_start|>"] == 65530
    assert tokenizer.token2idx[b"<|im_end|>"] == 65531
    assert tokenizer.token2idx[b"<|endoftext|>"] == 65532


def test_compat_vocab_roundtrip_chatml_special_tokens():
    tokenizer = TRIE_TOKENIZER(str(VOCAB_COMPAT), add_endoftext_token=False)
    text = "<|im_start|>System: hello<|im_end|><|endoftext|>"

    token_ids = tokenizer.encode(text)

    assert token_ids[-2:] == [65531, 65532]
    assert tokenizer.decode(token_ids) == text


def test_world_tokenizer_respects_vocab_file_and_eot_id():
    tokenizer = get_world_tokenizer(
        world_add_endoftext_token=True,
        world_vocab_file="./rwkv_vocab_v20250609_compat.txt",
        world_endoftext_token_id=65532,
    )

    assert tokenizer.token2idx[b"<|im_start|>"] == 65530
    assert tokenizer.token2idx[b"<|im_end|>"] == 65531
    assert tokenizer.token2idx[b"<|endoftext|>"] == 65532


def test_world_tokenizer_defaults_match_20250609_compat_branch():
    tokenizer = get_world_tokenizer()

    assert tokenizer.token2idx[b"<|im_start|>"] == 65530
    assert tokenizer.token2idx[b"<|im_end|>"] == 65531
    assert tokenizer.token2idx[b"<|endoftext|>"] == 65532
