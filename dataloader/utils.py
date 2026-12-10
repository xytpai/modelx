import json
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path


# Combined raw-file budget per load across all datasets/categories/ranks.
# A single oversized file is loaded alone; this is not a decoded RAM limit.
LOAD_BYTES = 4_000_000_000


def find_jsonl_files(root: str | Path, *, load_round: int = 0):
    """Select the next deterministic file group without reading file contents."""
    root = Path(root).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"data path does not exist: {root}")
    if root.is_file():
        if root.suffix != ".jsonl":
            raise ValueError("expected a JSONL file or a directory of JSONL files")
        return [root]

    # Accept a published repository, the combined download root, data/, or a subset.
    # Never recursively mix build archives/docs into a recognized release root.
    if (root / "data").is_dir():
        roots = [root / "data"]
    else:
        roots = [root / name / "data" for name in ("datax-open", "datax-close")
                 if (root / name / "data").is_dir()]
        roots = roots or [root]
    files = sorted((p for directory in roots for p in directory.rglob("*.jsonl")
                    if p.is_file()), key=str)
    sizes = {p: p.stat().st_size for p in files}
    if sum(sizes.values()) <= LOAD_BYTES:
        return files

    # Every file occurs once per cycle; all ranks build identical groups.
    random.Random(42).shuffle(files)
    groups, group, size = [], [], 0
    for path in files:
        if group and size + sizes[path] > LOAD_BYTES:
            groups.append(group)
            group, size = [], 0
        group.append(path)
        size += sizes[path]
    if group:
        groups.append(group)
    return sorted(groups[load_round % len(groups)], key=str)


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
