import sys
import json
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path


# Raw code-file size target per load, shared by all ranks (not a RAM limit).
CODE_LOAD_BYTES = 32_000_000_000


def find_jsonl_files(root: str | Path, *, load_round: int = 0):
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"data path does not exist: {root}")
    # Temporarily disable the Agent subset; leave other data/loading unchanged.
    parts = root.resolve().parts
    if parts[-1] == "agent" or any(
        a == "data" and b == "agent" for a, b in zip(parts, parts[1:])
    ):
        return []
    if root.is_file():
        if root.suffix != ".jsonl":
            raise ValueError("expected a JSONL file or a directory of JSONL files")
        return [root]
    files = [
        path for path in root.rglob("*.jsonl")
        if path.is_file() and "agent" not in path.relative_to(root).parts[:-1]
    ]
    # Size-derived code shard groups; explicit single files stay explicit.
    root_parts = root.resolve().parts
    in_code = root_parts[-1] == "code" or any(
        a == "data" and b == "code" for a, b in zip(root_parts, root_parts[1:])
    )
    code_files = sorted(
        (p for p in files if in_code or "code" in p.relative_to(root).parts[:-1]), key=str
    )
    if code_files:
        total_bytes = sum(p.stat().st_size for p in code_files)
        # Estimate from average shard size; uneven shards can exceed the target.
        count = min(len(code_files), max(
            1, len(code_files) * CODE_LOAD_BYTES // max(total_bytes, 1),
        ))
        random.Random(42).shuffle(code_files)
        rounds = (len(code_files) + count - 1) // count
        start = (load_round % rounds) * count
        excluded = set(code_files) - set(code_files[start:start + count])
        files = [p for p in files if p not in excluded]

    def line_count(path: Path) -> int:
        with path.open("rb") as handle:
            return sum(1 for _ in handle)
    # Break equal line-count ties identically on every rank.
    return sorted(files, key=lambda path: (line_count(path), str(path)))


def load_jsonl_files(paths, num_workers=16, rank=0, world_size=1):
    """Load records in path order. Keep only index % world_size == rank."""
    def read_file(path):
        records = []
        with Path(path).open("rb") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    paths = iter(paths)
    records = []
    index = 0

    def take(file_records):
        nonlocal index
        for record in file_records:
            if index % world_size == rank:
                records.append(record)
            index += 1

    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        pending = deque()
        try:
            for path in islice(paths, num_workers):
                pending.append(pool.submit(read_file, path))
            while pending:
                take(pending.popleft().result())
                for path in islice(paths, 1):
                    pending.append(pool.submit(read_file, path))
        finally:
            for future in pending:
                future.cancel()
    return records


if __name__ == "__main__":
    jsonl_files = find_jsonl_files('../data/')
    datas = load_jsonl_files(jsonl_files)
    print(datas[0])
