"""Text keeps original tokens, with a context-only 5%-10% prefix."""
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


def encoded(text, **kwargs):
    loader = PretrainDataLoader(Tokenizer(), "/unused", **kwargs)
    return loader._encode(loader._to_sample({"text": text}))


@pytest.mark.parametrize("count", [0, 1, 2, 9, 10, 19, 20, 21, 100, 1000, 8191, 8192, 8193, 200000])
@pytest.mark.parametrize("limit", [None, 32, 8192])
def test_prefix_is_based_on_retained_text_tokens_and_keeps_suffix(count, limit):
    text = "x" * count
    ids, labels = encoded(text, max_seq_len=limit)
    assert ids == (Tokenizer().encode(text) + [0])[:limit]
    retained = min(count, len(ids))
    prefix = sum(t == IGNORE_INDEX for t in labels)
    if retained:
        assert max(1, (retained + 19) // 20) <= prefix <= max(1, retained // 10)
        if retained >= 10:
            assert .05 <= prefix / retained <= .10
        assert prefix >= 1
    else:
        assert prefix == 0
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]
    if len(ids) >= 2:
        assert any(t != IGNORE_INDEX for t in labels[1:])
    if count >= 8192 and limit == 8192:
        assert len(ids) == 8192 and 410 <= prefix <= 819
        assert ids[-1] != Tokenizer.eos_token_id  # No false EOS at a truncated tail.


def test_no_character_split_or_reencoding_at_prefix_boundary():
    class VariableWidthTokenizer:
        eos_token_id = 0
        def __init__(self):
            self.calls = []
        def encode(self, text, add_special_tokens=False):
            self.calls.append(text)
            # Many characters collapse into relatively few (multi-character) tokens.
            return list(range(10, 110))

    text = "Long code with whitespace.\n" * 1000
    tok = VariableWidthTokenizer()
    loader = PretrainDataLoader(tok, "/unused", max_seq_len=80)
    ids, labels = loader._encode(loader._to_sample({"text": text, "meta": {"title": "IGNORE"}}))
    assert tok.calls == [text]
    assert ids == list(range(10, 90))
    prefix = sum(t == IGNORE_INDEX for t in labels)
    assert 4 <= prefix <= 8
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]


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
    loader = PretrainDataLoader(Tokenizer(), "/unused")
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
    assert get_config("2B", max_seq_len=8192).max_seq_len == 8192
    assert "**not** override" in readme  # Resumed configuration remains explicit.
