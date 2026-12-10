"""Current Open/Close role/content schema and Close train_turns_mask."""
from copy import deepcopy
import json

import pytest
import torch

from dataloader import IGNORE_INDEX, PretrainDataLoader


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(c) for c in text]


def cot():
    return {
        "id": "NOT_MODEL_INPUT", "language": "en",
        "meta": {"category": "NOT_MODEL_INPUT", "train_turns_mask": [False, True]},
        "messages": [
            {"role": "user", "content": "3x=15"},
            {"role": "assistant", "content": "<think>\nDivide by 3.\n</think>\n\nx=5"},
        ],
    }


def test_current_close_cot_content_is_preserved_without_double_wrapping():
    record = cot()
    before = deepcopy(record)
    loader = PretrainDataLoader(Tokenizer(), "/unused")
    sample = loader._to_sample(record)
    assert sample == [
        ("User: ", False), ("3x=15", False),
        ("\nAssistant: ", False), (record["messages"][1]["content"], True),
    ]
    ids, labels = loader._encode(sample)
    assert ids == Tokenizer().encode("".join(s for s, _ in sample)) + [0]
    assert [x for x in labels if x != IGNORE_INDEX] == Tokenizer().encode(record["messages"][1]["content"]) + [0]
    assert record == before


@pytest.mark.parametrize("mask", [
    None, [False, False, False, True], [False, True, False, False],
    [True, False, True, True], [False, False, False, False],
])
def test_mask_is_message_aligned_and_disabled_content_is_kept(mask):
    messages = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "<think>R</think>A2"},
    ]
    record = {"meta": {"train_turns_mask": mask}, "messages": messages}
    before = deepcopy(record)
    loader = PretrainDataLoader(Tokenizer(), "/unused")
    sample = loader._to_sample(record)
    for i, message in enumerate(messages):
        enabled = message["role"] == "assistant" and (mask is None or mask[i])
        assert sample[2*i+1] == (message["content"], enabled)
    ids, labels = loader._encode(sample)
    assert ids == Tokenizer().encode("".join(s for s, _ in sample)) + [0]
    targets = [t for s, enabled in sample if enabled for t in Tokenizer().encode(s)]
    if mask is None or mask[-1]:
        targets += [0]
    assert [x for x in labels if x != IGNORE_INDEX] == targets
    assert record == before


@pytest.mark.parametrize("bad", [[], [True], [False, 1], [False, "true"], "01", {"0": False}])
def test_invalid_mask_fails_instead_of_ignoring_it(bad):
    record = cot()
    record["meta"]["train_turns_mask"] = bad
    with pytest.raises(ValueError, match="one boolean per message"):
        PretrainDataLoader(Tokenizer(), "/unused")._to_sample(record)


@pytest.mark.parametrize("extra", [
    {"reasoning_content": "Already normalized in current data"},
    {"loss": False},
    {"tool_calls": [{"function": {"name": "call"}}]},
])
def test_legacy_fields_are_not_silently_dropped_or_double_rendered(extra):
    record = cot()
    record["messages"][1].update(extra)
    with pytest.raises(ValueError, match="role/content only"):
        PretrainDataLoader(Tokenizer(), "/unused")._to_sample(record)


@pytest.mark.parametrize("location", ["record", "meta"])
def test_nonempty_tools_are_not_silently_ignored(location):
    record = cot()
    target = record if location == "record" else record["meta"]
    target["tools"] = [{"function": {"name": "search"}}]
    with pytest.raises(ValueError, match="tool definitions"):
        PretrainDataLoader(Tokenizer(), "/unused")._to_sample(record)


def test_current_cot_truncation_and_batches(tmp_path):
    path = tmp_path / "one.jsonl"
    path.write_text(json.dumps(cot()) + "\n")
    loader = PretrainDataLoader(Tokenizer(), path)
    ids, labels = loader._encode(loader._to_sample(cot()))
    for limit in [8, 30, len(ids), len(ids)+10]:
        limited = PretrainDataLoader(Tokenizer(), path, max_seq_len=limit, num_workers=1)
        assert limited._encode(limited._to_sample(cot())) == (ids[:limit], labels[:limit])
        batches = list(limited)
        if not any(t != IGNORE_INDEX for t in labels[:limit][1:]):
            assert batches == [] and limited.num_batches == 0
        else:
            assert len(batches) == limited.num_batches == 1
            width = min(limit, len(ids))
            assert batches[0]["input_ids"][0, :width].tolist() == ids[:limit]
            assert batches[0]["labels"][0, :width].tolist() == labels[:limit]


def test_all_masked_record_does_not_train_eos_or_produce_nan(tmp_path):
    disabled = cot()
    disabled["meta"]["train_turns_mask"] = [False, False]
    loader = PretrainDataLoader(Tokenizer(), "/unused")
    _, labels = loader._encode(loader._to_sample(disabled))
    assert all(t == IGNORE_INDEX for t in labels)
    path = tmp_path / "samples.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [disabled, cot()]) + "\n")
    batches = list(PretrainDataLoader(Tokenizer(), path, num_workers=1))
    assert len(batches) == 1
    targets = batches[0]["labels"][:, 1:]
    from model import token_loss
    assert torch.isfinite(token_loss(torch.randn(1, targets.shape[1], 128), targets))


def test_text_prefix_and_metadata_stay_separate():
    record = {"text": "# Book\nAuthor\nChapter\n\nBody", "meta": {
        "title": "Book", "train_turns_mask": [False], "source_trace": {"id": "IGNORE"},
    }}
    loader = PretrainDataLoader(Tokenizer(), "/unused")
    sample = loader._to_sample(record)
    assert sample == record["text"]
    ids, labels = loader._encode(sample)
    assert ids == Tokenizer().encode(record["text"]) + [0]
    prefix = next(i for i, value in enumerate(labels) if value != IGNORE_INDEX)
    assert 1 <= prefix <= len(record["text"]) // 10
    assert labels == [IGNORE_INDEX] * prefix + ids[prefix:]
