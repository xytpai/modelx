"""Supervised-token mixing replaces the never-implemented integer repeat API."""
from copy import deepcopy
import json
import math
from pathlib import Path

import pytest
import torch

from dataloader import DataXMixtureLoader, IGNORE_INDEX, parse_sampling_weights
from dataloader.sampling import DEFAULT_WEIGHTS, matches_pool, release_pools
from model import ModelArgs, Transformer
import train


class Tokenizer:
    eos_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 100 + 2 for c in text]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        return {"input_ids": self.encode(text), "offset_mapping": [(i, i+1) for i in range(len(text))]}


def make_release(root, count=12):
    def write(dataset, category, name, records):
        path = root/dataset/"data"/category/(name+".jsonl")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path
    for category, width in [("code",31), ("periodicals",91), ("wiki",15), ("books",51)]:
        # Two files per pool to exercise persistent file rotation, not just replay.
        for shard in range(2):
            write("datax-open", category, str(shard), [
                {"text": f"{category}:{shard}:{i}:" + "word " * width}
                for i in range(count)
            ])
    write("datax-close", "books", "close", [{"text": "Close book body."} for _ in range(count)])
    for dataset in ["datax-open", "datax-close"]:
        records = []
        for i in range(count):
            records.append({
                "meta": {"train_turns_mask": [False, True]},
                "messages": [{"role": "user", "content": f"Question{i}"},
                             {"role": "assistant", "content": f"Answer {i}."}],
            })
            if dataset == "datax-close":
                records.append({
                    "meta": {"train_turns_mask": [False, True]},
                    "messages": [{"role": "user", "content": f"Reason{i}"},
                                 {"role": "assistant", "content": "<think>" + "R"*60 + f"</think>A{i}"}],
                })
        write(dataset, "qa", "mixed", records)
    return root


def loader(root, **kwargs):
    return DataXMixtureLoader(Tokenizer(), root, max_seq_len=128, num_workers=2,
                             load_bytes=60_000, **kwargs)


def consume(instance, count):
    it = iter(instance)
    result = []
    try:
        for _ in range(count):
            batch = next(it)
            result.append((batch["sampling_pool"], batch["input_ids"].tolist(), batch["labels"].tolist()))
            instance.commit_batch(int((batch["labels"][:, 1:] != IGNORE_INDEX).sum()))
    finally:
        it.close()
    return result


def test_parse_relative_weights_not_record_repeat_counts():
    assert parse_sampling_weights() == DEFAULT_WEIGHTS
    assert parse_sampling_weights("code=0.5,open_qa=1.5,books=0") == {"code": .5, "open_qa": 1.5}
    assert parse_sampling_weights({"close_qa": 12, "close_cot": 3}) == {"close_qa":12., "close_cot":3.}


@pytest.mark.parametrize("value", [
    "", {}, [], "qa=2", "code=nan", "code=inf", "code=-1", "code=0", "code=1,code=2",
    "code=1,", "code", "=1", "../qa=1", {"code": True}, {"code": "2"}, {"missing":1},
])
def test_invalid_sampling_weights(value):
    with pytest.raises(ValueError):
        parse_sampling_weights(value)


def test_close_cot_is_classified_per_record_not_filename():
    qa = {"messages": [{"role":"user","content":"Explain <think>...</think>"},
                       {"role":"assistant","content":"A"}]}
    cot = {"messages": [{"role":"assistant","content":"<think>R</think>A"}]}
    assert matches_pool("close_qa", qa) and not matches_pool("close_cot", qa)
    assert matches_pool("close_cot", cot) and not matches_pool("close_qa", cot)
    assert matches_pool("open_qa", cot)  # Open QA remains its own source pool.
    with pytest.raises(ValueError):
        matches_pool("books", qa)


def test_all_pools_are_present_from_first_seven_batches_and_shares_converge(tmp_path):
    root = make_release(tmp_path)
    instance = loader(root)
    first = consume(instance, 7)
    assert {row[0] for row in first} == set(DEFAULT_WEIGHTS)
    consume(instance, 1200)
    stats = instance.sampling_stats()
    total = sum(stats["sampling_loss_tokens"].values())
    assert total > 0
    for name, weight in DEFAULT_WEIGHTS.items():
        assert abs(stats["sampling_shares"][name] - weight/100) < .004
    # Longer samples require fewer batches, not the same step proportions.
    code_steps, qa_steps = instance.pools["code"]["steps"], instance.pools["open_qa"]["steps"]
    assert code_steps/qa_steps < DEFAULT_WEIGHTS["code"]/DEFAULT_WEIGHTS["open_qa"]
    assert sum(instance.budgets.values()) == 60_000
    assert all(p["window"] is None or p["window"]["raw_bytes"] <= instance.budgets[k]
               for k,p in instance.pools.items())


def test_raw_windows_are_bounded_and_all_pool_files_advance(tmp_path):
    make_release(tmp_path, count=25)
    instance = DataXMixtureLoader(Tokenizer(), tmp_path, sampling_weights="books=1",
                                 max_seq_len=128, num_workers=1, load_bytes=900)
    seen = consume(instance, 170)
    assert len(seen) == 170
    state = instance.pools["books"]
    assert state["cursor"]["cycle"] >= 1
    assert state["windows"] > 3
    assert state["window"] is None or state["window"]["raw_bytes"] <= 900


def test_resume_replays_exact_remaining_batches_and_token_counters(tmp_path):
    make_release(tmp_path)
    original = loader(tmp_path)
    consume(original, 39)
    state = original.state_dict()
    before = deepcopy(state)
    expected = consume(original, 80)
    restarted = loader(tmp_path)
    restarted.load_state_dict(state)
    actual = consume(restarted, 80)
    assert actual == expected
    assert restarted.state_dict() == original.state_dict()
    assert state == before


def test_uncommitted_batch_is_replayed_on_close(tmp_path):
    make_release(tmp_path)
    instance = loader(tmp_path)
    it = iter(instance)
    batch = next(it)
    with pytest.raises(RuntimeError, match="after committing"):
        instance.state_dict()
    it.close()
    it = iter(instance)
    again = next(it)
    assert again["sampling_pool"] == batch["sampling_pool"]
    assert torch.equal(again["input_ids"], batch["input_ids"])
    instance.commit_batch(int((again["labels"][:,1:] != -100).sum()))
    it.close()
    assert sum(instance.sampling_stats()["sampling_loss_tokens"].values()) > 0


def test_changed_configuration_requires_explicit_reset(tmp_path):
    make_release(tmp_path)
    instance = loader(tmp_path)
    consume(instance, 8)
    state = instance.state_dict()
    for changed in [loader(tmp_path, batch_size=2), loader(tmp_path, seed=43),
                    loader(tmp_path, sampling_weights="code=1,open_qa=1")]:
        with pytest.raises(ValueError, match="incompatible"):
            changed.load_state_dict(state)
    (tmp_path/"datax-open/data/code/0.jsonl").write_text('{"text":"Changed data"}\n')
    with pytest.raises(ValueError, match="incompatible"):
        loader(tmp_path).load_state_dict(state)


def test_missing_or_empty_pool_fails_not_silently_renormalizes(tmp_path):
    make_release(tmp_path)
    for path in (tmp_path/"datax-close/data/qa").glob("*.jsonl"):
        path.write_text('{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}\n')
    instance = loader(tmp_path, sampling_weights="close_cot=1")
    with pytest.raises(ValueError, match="no common usable batches"):
        consume(instance, 1)
    (tmp_path/"missing").mkdir()
    with pytest.raises(ValueError, match="no JSONL"):
        release_pools(tmp_path/"missing", {"code":1})


def test_oversized_record_is_rejected_without_violating_budget(tmp_path):
    make_release(tmp_path)
    instance = DataXMixtureLoader(Tokenizer(), tmp_path, sampling_weights="code=1",
                                 load_bytes=10, max_seq_len=128, num_workers=1)
    with pytest.raises(ValueError, match="one record exceeds"):
        consume(instance, 1)


def test_cli_selects_datax_weights(monkeypatch):
    received = []
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(train, "run", lambda cli: received.append(cli))
    train.main(["--steps","1","--sampling","datax"])
    train.main(["--steps","1","--sampling-weights","code=.5,close_qa=1.5"])
    assert received[0].sampling == "datax" and received[0].sampling_weights is None
    assert received[1].sampling_weights == {"code":.5,"close_qa":1.5}
    with pytest.raises(SystemExit):
        train.main(["--steps","1","--sampling-weights","qa=1"])


def test_training_checkpoint_saves_committed_sampling_state(tmp_path):
    root = make_release(tmp_path/"release")
    instance = loader(root)
    args = ModelArgs(name="tiny", dim=16, n_layers=1, n_heads=2, n_kv_heads=1,
                     head_dim=8, vocab_size=128, ffn_type="dense", intermediate_size=24,
                     num_experts=0, num_activated_experts=0, max_seq_len=128)
    model = Transformer(args)
    steps, loss = train.train(model, instance, torch.optim.SGD(model.parameters(), lr=.01),
                             output=tmp_path/"out", max_steps=21, log_interval=7, save_interval=21)
    assert steps == 21 and math.isfinite(loss)
    _, _, saved = train.load_checkpoint(tmp_path/"out")
    assert saved["progress"]["data_state"] == instance.state_dict()
    assert sum(saved["progress"]["sampling_loss_tokens"].values()) == saved["progress"]["loss_tokens"]
    restarted = loader(root)
    restarted.load_state_dict(saved["progress"]["data_state"])
    assert consume(instance, 10) == consume(restarted, 10)
