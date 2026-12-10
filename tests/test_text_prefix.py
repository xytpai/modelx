"""Only text uses a 5%-10% token prefix capped at 128 original characters."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import random

import pytest
import torch

from dataloader import IGNORE_INDEX, PretrainDataLoader
from model import get_config, token_loss


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        assert return_offsets_mapping is True
        return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def encoded(text, **kwargs):
    loader = PretrainDataLoader(Tokenizer(), "/unused", **kwargs)
    return loader._encode(loader._to_sample({"text": text}))


@pytest.mark.parametrize("count", [0, 1, 2, 9, 10, 19, 20, 21, 100, 127, 128, 129, 1000, 1280, 2560, 2561, 8191, 8192, 8193, 200000])
@pytest.mark.parametrize("limit", [None, 1, 2, 20, 21, 32, 8192])
def test_prefix_is_based_on_retained_text_tokens_and_keeps_suffix(count, limit):
    text = "x" * count
    ids, labels = encoded(text, max_seq_len=limit)
    assert ids == (Tokenizer().encode(text) + [0])[:limit]
    retained = min(count, len(ids))
    prefix = sum(t == IGNORE_INDEX for t in labels)
    if retained:
        lower = min(128, max(1, (retained + 19) // 20))
        upper = min(128, max(1, retained // 10))
        assert lower <= prefix <= upper
        if 10 <= retained <= 2560:
            assert .05 <= prefix / retained <= .10
        if retained >= 2:
            assert prefix < retained  # Keep a real text target, not only EOS.
        assert 1 <= prefix <= 128
    else:
        assert prefix == 0
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]
    if len(ids) >= 2:
        assert any(t != IGNORE_INDEX for t in labels[1:])
    if count >= 8192 and limit == 8192:
        assert len(ids) == 8192 and prefix == 128
        assert ids[-1] != Tokenizer.eos_token_id  # No false EOS at a truncated tail.


def test_no_character_split_or_reencoding_at_prefix_boundary():
    class VariableWidthTokenizer:
        eos_token_id = 0
        def __init__(self):
            self.calls = []
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            assert add_special_tokens is False and return_offsets_mapping is True
            self.calls.append(text)
            # Each token covers 20 characters; the seventh straddles character 128.
            return {"input_ids": list(range(10, 110)),
                    "offset_mapping": [(i * 20, (i + 1) * 20) for i in range(100)]}

    text = "ABCD" * 500
    tok = VariableWidthTokenizer()
    loader = PretrainDataLoader(tok, "/unused", max_seq_len=80)
    ids, labels = loader._encode(loader._to_sample({"text": text, "meta": {"title": "IGNORE"}}))
    assert tok.calls == [text]
    assert ids == list(range(10, 90))
    prefix = sum(t == IGNORE_INDEX for t in labels)
    assert 4 <= prefix <= 6  # Not 128 tokens, and no 20-token minimum.
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]
    assert labels[6] == ids[6]  # Character 128 lies inside this token: supervise it.


@pytest.mark.parametrize("token_chars", [1, 3, 10, 129])
def test_cap_uses_character_offsets_not_token_count(token_chars):
    class WideTokenizer:
        eos_token_id = 0
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            assert add_special_tokens is False and return_offsets_mapping is True
            return {"input_ids": [7] * 3000,
                    "offset_mapping": [(i * token_chars, (i + 1) * token_chars)
                                       for i in range(3000)]}

    text = "x" * (3000 * token_chars)
    loader = PretrainDataLoader(WideTokenizer(), "/unused")
    ids, labels = loader._encode(loader._to_sample({"text": text}))
    prefix = 128 // token_chars
    # 5% of 3000 is 150, so the character limit always takes precedence here.
    assert ids == [7] * 3000 + [0]
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]


def test_multitoken_unicode_character_cap_can_exceed_128_tokens():
    class ByteLikeTokenizer:
        eos_token_id = 0
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            # Simulate two byte-fallback tokens for each Unicode character.
            return {"input_ids": [7, 8] * len(text),
                    "offset_mapping": [(i, i + 1) for i in range(len(text)) for _ in range(2)]}

    loader = PretrainDataLoader(ByteLikeTokenizer(), "/unused", max_seq_len=8192)
    ids, labels = loader._encode(loader._to_sample({"text": "你😊" * 3000}))
    assert ids == ([7, 8] * 6000)[:8192]
    assert labels == [IGNORE_INDEX] * 256 + ids[256:]  # 128 chars, not 128 tokens.


def test_missing_offsets_for_long_text_is_explicit_not_an_approximation():
    class EncodeOnly:
        eos_token_id = 0
        def encode(self, text, add_special_tokens=False):
            return [1] * len(text)

    loader = PretrainDataLoader(EncodeOnly(), "/unused")
    with pytest.raises(ValueError, match="return_offsets_mapping"):
        loader._encode(loader._to_sample({"text": "x" * 129}))


def test_suffix_loss_includes_first_suffix_token_and_eos_only():
    loader = PretrainDataLoader(Tokenizer(), "/unused")
    text = "ABCD" * 25
    ids, labels = loader._encode(loader._to_sample({"text": text}))
    prefix = sum(t == IGNORE_INDEX for t in labels)
    assert 5 <= prefix <= 10
    batch = loader._collate([(ids, labels)])
    logits = torch.randn(1, batch["input_ids"].shape[1], 128, requires_grad=True)
    actual = token_loss(logits[:, :-1], batch["labels"][:, 1:])
    expected = torch.nn.functional.cross_entropy(
        logits[0, prefix - 1:len(ids) - 1], torch.tensor(ids[prefix:]),
    )
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.count_nonzero(logits.grad[0, :prefix - 1]) == 0
    assert torch.count_nonzero(logits.grad[0, prefix - 1]) > 0
    assert torch.count_nonzero(logits.grad[0, len(ids) - 1:]) == 0


def test_prefix_selection_is_deterministic_across_ranks_threads_and_loads():
    texts = [f"sample {i} " * 100 for i in range(30)]
    state = random.getstate()
    expected = [encoded(text) for text in texts]
    for rank in range(8):
        loader = PretrainDataLoader(Tokenizer(), "/unused", rank=rank, world_size=8)
        loader.set_epoch(1000)
        with ThreadPoolExecutor(max_workers=4) as pool:
            actual = list(pool.map(lambda text: loader._encode(loader._to_sample({"text": text})), texts))
        assert actual == expected
    assert random.getstate() == state
    assert [encoded(t, seed=43) for t in texts] != expected
    assert len({sum(v == IGNORE_INDEX for v in labels) for _, labels in expected}) > 1


def test_conversation_prefix_and_masks_do_not_use_text_percentage():
    class ChatTokenizer(Tokenizer):
        def __call__(self, *args, **kwargs):
            pytest.fail("The text-only character cap must never run on conversations")

    loader = PretrainDataLoader(ChatTokenizer(), "/unused")
    answer = "<think>" + "R" * 1000 + "</think>A"
    sample = loader._to_sample({
        "meta": {"train_turns_mask": [False, True]},
        "messages": [{"role": "user", "content": "Q"},
                     {"role": "assistant", "content": answer}],
    })
    _, labels = loader._encode(sample)
    assert [t for t in labels if t != IGNORE_INDEX] == Tokenizer().encode(answer) + [0]


def test_training_example_uses_explicit_8192_context():
    root = Path(__file__).resolve().parents[1]
    readme = (root / "README.md").read_text()
    assert "--max-seq-len 8192" in readme
    assert "--max-seq-len 4096" not in readme
    assert "--output-dir checkpoints/datax-2B \\" in readme
    assert "datax-2B-8k" not in readme
    assert "cap that prefix at 128 original" in readme
    assert "no 20-token minimum" in readme
    assert get_config("2B", max_seq_len=8192).max_seq_len == 8192
    assert "**not** override" in readme  # Resumed configuration remains explicit.
