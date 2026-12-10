"""All Open/Close categories share a byte-bounded, deterministic file rotation."""
from collections import Counter
import json
from pathlib import Path
import random

import pytest

from dataloader import PretrainDataLoader
import dataloader.utils as utils
from dataloader.utils import find_jsonl_files, load_jsonl_files


def write(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": index}) + "\n")
    return path


def collect_cycle(root):
    first = find_jsonl_files(root)
    if not first:
        return []
    groups = [first]
    for index in range(1, 1000):
        selected = find_jsonl_files(root, load_round=index)
        if selected == first:
            return groups
        groups.append(selected)
    pytest.fail("file rotation did not cycle")


def test_default_budget_and_small_release(tmp_path):
    assert utils.LOAD_BYTES == 4_000_000_000
    files = [write(tmp_path / category / f"{i}.jsonl", i)
             for i, category in enumerate(["books", "wiki", "periodicals", "qa", "code"])]
    assert find_jsonl_files(tmp_path) == sorted(files, key=str)
    assert find_jsonl_files(tmp_path, load_round=1000) == sorted(files, key=str)


@pytest.mark.parametrize("count,group_size", [(0,3), (1,3), (9,3), (10,3), (11,3), (20,4)])
def test_groups_cover_every_category_once_before_repeating(tmp_path, monkeypatch, count, group_size):
    categories = ["books", "wiki", "periodicals", "qa", "code", "agent", "cot"]
    files = [write(tmp_path / categories[i % len(categories)] / f"{i:04}.jsonl", f"{i:04}")
             for i in range(count)]
    shard_bytes = len(json.dumps({"id": "0000"}) + "\n")
    monkeypatch.setattr(utils, "LOAD_BYTES", shard_bytes * group_size)
    before = random.getstate()
    groups = collect_cycle(tmp_path)
    assert random.getstate() == before
    assert Counter(p for group in groups for p in group) == Counter(files)
    assert all(sum(p.stat().st_size for p in group) <= utils.LOAD_BYTES for group in groups)
    if files:
        expected = sorted(files, key=str)
        if count > group_size:
            random.Random(42).shuffle(expected)
        assert set(groups[0]) == set(expected[:group_size])
        assert [len(g) for g in groups] == [
            min(group_size, count - i) for i in range(0, count, group_size)
        ]
        for i, group in enumerate(groups):
            assert group == find_jsonl_files(tmp_path, load_round=i + len(groups))


@pytest.mark.parametrize("sizes", [
    [5, 9, 3, 7, 1, 2], [10, 10, 10], [31, 1, 4, 22], [0, 0, 0], [0, 11, 0, 2],
])
def test_actual_bytes_not_average_estimate_and_oversized_files_alone(tmp_path, monkeypatch, sizes):
    monkeypatch.setattr(utils, "LOAD_BYTES", 10)
    paths = []
    for i, size in enumerate(sizes):
        p = tmp_path / f"{i:03}.jsonl"
        p.write_bytes(b"x" * size)
        paths.append(p)
    groups = collect_cycle(tmp_path)
    assert Counter(p for group in groups for p in group) == Counter(paths)
    for group in groups:
        total = sum(p.stat().st_size for p in group)
        assert total <= 10 or (len(group) == 1 and total > 10)


def test_release_roots_only_load_published_data(tmp_path, monkeypatch):
    files = []
    for name in ["datax-open", "datax-close"]:
        root = tmp_path / name
        for category in ["books", "qa"]:
            files.append(write(root / "data" / category / "one.jsonl", f"{name}/{category}"))
        for archive in ["docs", "licenses", "build/prepared/data"]:
            write(root / archive / "not-training.jsonl", "IGNORE")
        assert set(find_jsonl_files(root)) == set(files[-2:])
        assert find_jsonl_files(root) == find_jsonl_files(root / "data")
    write(tmp_path / "unrelated" / "one.jsonl", "IGNORE")
    assert set(find_jsonl_files(tmp_path)) == set(files)
    # Both repos and all categories share one group budget, not one per repo/task.
    monkeypatch.setattr(utils, "LOAD_BYTES", max(p.stat().st_size for p in files))
    groups = collect_cycle(tmp_path)
    assert len(groups) == 4
    assert Counter(p for group in groups for p in group) == Counter(files)


def test_discovery_never_opens_jsonl_contents(tmp_path, monkeypatch):
    files = [write(tmp_path / "data" / f"{i}.jsonl", i) for i in range(9)]
    monkeypatch.setattr(utils, "LOAD_BYTES", 3 * files[0].stat().st_size)

    def forbid(*args, **kwargs):
        pytest.fail("File discovery must use stat, not read/scan file contents")

    monkeypatch.setattr(Path, "open", forbid)
    assert len(find_jsonl_files(tmp_path, load_round=1)) == 3
    assert find_jsonl_files(files[0], load_round=100) == [files[0]]


def test_eight_rank_partition_is_unchanged_in_every_group(tmp_path, monkeypatch):
    files = [write(tmp_path / ("qa" if i % 2 else "wiki") / f"{i:04}.jsonl", f"{i:04}")
             for i in range(31)]
    monkeypatch.setattr(utils, "LOAD_BYTES", files[0].stat().st_size * 11)
    for group in collect_cycle(tmp_path):
        full = load_jsonl_files(group, num_workers=2)
        shards = [load_jsonl_files(group, num_workers=2, rank=r, world_size=8) for r in range(8)]
        assert all(shards[r] == full[r::8] for r in range(8))
        assert Counter(row["id"] for shard in shards for row in shard) == Counter(row["id"] for row in full)


def test_loader_rotates_all_categories_independently_of_training_step(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token_id = 0
        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    paths = []
    for i, category in enumerate(["books", "qa", "wiki", "periodicals", "code"]):
        p = tmp_path / "data" / category / f"{i}.jsonl"
        p.parent.mkdir(parents=True)
        p.write_text("".join(json.dumps({"text": f"{i}{j}"}) + "\n" for j in range(16)))
        paths.append(p)
    monkeypatch.setattr(utils, "LOAD_BYTES", paths[0].stat().st_size * 2)
    expected_groups = collect_cycle(tmp_path)
    assert len(expected_groups) == 3
    loaders = [PretrainDataLoader(Tokenizer(), tmp_path, rank=r, world_size=8, num_workers=1)
               for r in range(8)]
    actual = []
    for step in [0, 100, 1000, 2000]:
        texts = []
        for loader in loaders:
            loader.set_epoch(step)
            for batch in loader:
                ids = batch["input_ids"][0]
                length = int(batch["attention_mask"][0].sum())
                texts.append("".join(chr(v) for v in ids[:length - 1].tolist()))
        actual.append(Counter(texts))
    for i, group in enumerate(expected_groups):
        assert actual[i] == Counter(f"{p.stem}{j}" for p in group for j in range(16))
    assert actual[3] == actual[0]
