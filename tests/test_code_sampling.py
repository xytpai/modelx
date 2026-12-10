"""Size-derived code shard groups; reading/encoding/batching stay unchanged."""
from collections import Counter
import json
import random

import pytest

from dataloader import PretrainDataLoader
import dataloader.utils as utils
from dataloader.utils import find_jsonl_files, load_jsonl_files


def write(path, index):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": index}) + "\n")
    return path


@pytest.mark.parametrize("count,group_size", [
    (0, 3), (1, 3), (9, 3), (10, 3), (11, 3), (20, 4), (107, 11),
])
def test_size_derived_count_and_other_tasks_unchanged(tmp_path, monkeypatch, count, group_size):
    root = tmp_path / "data"
    code = [write(root / "code" / f"{i:05d}.jsonl", f"{i:05d}") for i in range(count)]
    shard_bytes = len(json.dumps({"id": "00000"}) + "\n")
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", shard_bytes * group_size)
    # Other task, similarly named folder and file must not be subsampled.
    others = [write(root / "qa" / "code.jsonl", "qa"),
              write(root / "cot" / "one.jsonl", "cot"),
              write(root / "code_notes" / "one.jsonl", "notes")]
    state = random.getstate()
    result = find_jsonl_files(root)
    assert random.getstate() == state
    selected = sorted(code, key=str)
    random.Random(42).shuffle(selected)
    assert set(result) == set(others + selected[:group_size])
    assert result == find_jsonl_files(root)
    assert len([p for p in result if p.parent.name == "code"]) == min(count, group_size)
    assert all(p.exists() for p in code + others)


def test_default_budget_keeps_small_datasets(tmp_path):
    assert utils.CODE_LOAD_BYTES == 32_000_000_000
    files = [write(tmp_path / "code" / f"{i}.jsonl", i) for i in range(20)]
    assert set(find_jsonl_files(tmp_path)) == set(files)


@pytest.mark.parametrize("budget", [1, 100, 1_000_000])
def test_count_uses_total_bytes_and_is_clamped(tmp_path, monkeypatch, budget):
    files = [write(tmp_path / "code" / f"{i}.jsonl", "x" * size)
             for i, size in enumerate([1, 3, 20, 500])]
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", budget)
    expected = min(len(files), max(1, len(files) * budget // sum(p.stat().st_size for p in files)))
    assert len(find_jsonl_files(tmp_path)) == expected


def test_zero_byte_code_files_do_not_divide_by_zero(tmp_path):
    files = []
    for i in range(3):
        path = tmp_path / "code" / f"{i}.jsonl"
        path.parent.mkdir(exist_ok=True)
        path.touch()
        files.append(path)
    assert set(find_jsonl_files(tmp_path)) == set(files)


def test_rotation_covers_all_shards_then_restarts(tmp_path, monkeypatch):
    files = [write(tmp_path / "code" / f"{i}.jsonl", i) for i in range(7)]
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", 3 * files[0].stat().st_size)
    expected = sorted(files, key=str)
    random.Random(42).shuffle(expected)
    selected = [find_jsonl_files(tmp_path, load_round=i) for i in range(6)]
    assert [len(group) for group in selected] == [3, 3, 1, 3, 3, 1]
    for i in range(3):
        assert set(selected[i]) == set(expected[i * 3:(i + 1) * 3])
        assert selected[i + 3] == selected[i]
    assert Counter(path for group in selected[:3] for path in group) == Counter(files)


def test_parent_and_code_directory_select_same_shards(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for i in range(31):
        write(root / "code" / f"{i:05d}.jsonl", i)
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", 50)
    for load_round in range(4):
        selected = find_jsonl_files(root, load_round=load_round)
        assert selected == find_jsonl_files(root / "code", load_round=load_round)
        assert find_jsonl_files(tmp_path, load_round=load_round) == selected
    monkeypatch.chdir(root / "code")
    assert {p.resolve() for p in find_jsonl_files(".")} == set(find_jsonl_files(root))
    explicit = root / "code" / "00000.jsonl"
    assert find_jsonl_files(explicit, load_round=100) == [explicit]


def test_unselected_files_are_not_read_even_for_line_count(tmp_path, monkeypatch):
    root = tmp_path / "data"
    code = [write(root / "code" / f"{i:05d}.jsonl", f"{i:05d}") for i in range(30)]
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", 3 * code[0].stat().st_size)
    random.Random(42).shuffle(code)
    # Check the second group rather than only the initial one.
    selected = set(code[3:6])
    excluded = set(code) - selected
    from pathlib import Path
    original = Path.open

    def checked_open(self, *args, **kwargs):
        assert self not in excluded, "Unselected code shards must not be opened"
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    assert set(find_jsonl_files(root, load_round=1)) == selected


def test_sampling_keeps_original_rank_record_partition(tmp_path, monkeypatch):
    root = tmp_path / "data"
    for i in range(100):
        write(root / "code" / f"{i:05d}.jsonl", i)
    for i in range(5):
        write(root / "qa" / f"{i:05d}.jsonl", 100 + i)
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", 100)
    for load_round in range(3):
        paths = find_jsonl_files(root, load_round=load_round)
        full = load_jsonl_files(paths, num_workers=2)
        ranks = [load_jsonl_files(find_jsonl_files(root, load_round=load_round),
                                 num_workers=2, rank=r, world_size=3)
                 for r in range(3)]
        assert Counter(r["id"] for rows in ranks for r in rows) == Counter(r["id"] for r in full)
        assert all(ranks[r] == full[r::3] for r in range(3))


def test_loader_rotates_independently_of_global_step_on_all_ranks(tmp_path, monkeypatch):
    class Tokenizer:
        eos_token_id = 0

        def encode(self, text, add_special_tokens=False):
            return [ord(c) for c in text]

    paths = []
    for i in range(5):
        path = tmp_path / "code" / f"{i}.jsonl"
        path.parent.mkdir(exist_ok=True)
        # Equal-sized files and enough records for every rank.
        path.write_text("".join(json.dumps({"messages": [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": f"{i}{j}"},
        ]}) + "\n" for j in range(4)))
        paths.append(path)
    monkeypatch.setattr(utils, "CODE_LOAD_BYTES", 2 * paths[0].stat().st_size)
    random.Random(42).shuffle(paths)
    loaders = [PretrainDataLoader(Tokenizer(), tmp_path, rank=r, world_size=2,
                                 num_workers=1) for r in range(2)]
    groups = []
    for step in [0, 100, 1000, 2000]:
        answers = []
        for loader in loaders:
            loader.set_epoch(step)
            for batch in loader:
                labels = batch["labels"][0]
                answers.append("".join(chr(v) for v in labels.tolist() if v > 0))
        groups.append(Counter(answers))
    for i, group in enumerate(groups[:3]):
        assert group == Counter(f"{p.stem}{j}" for p in paths[i * 2:(i + 1) * 2] for j in range(4))
    assert groups[3] == groups[0]
