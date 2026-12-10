"""Token-budget mixing of the published DataX Open/Close data trees.

File/byte cursors and cumulative *global supervised* token counts are checkpointed.
Each pool has a bounded raw-byte window; only local-rank features are retained.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random

import torch
import torch.distributed as dist

from .loader import IGNORE_INDEX, PretrainDataLoader
from .utils import LOAD_BYTES

DEFAULT_WEIGHTS = {
    "code": 30, "periodicals": 25, "wiki": 15, "books": 10,
    "open_qa": 5, "close_qa": 12, "close_cot": 3,
}


def parse_sampling_weights(value=None):
    """Relative supervised-token weights, not record repetition counts."""
    if value is None:
        value = DEFAULT_WEIGHTS
    if isinstance(value, str):
        result = {}
        try:
            for field in value.split(","):
                key, number = (part.strip() for part in field.split("="))
                if key in result:
                    raise ValueError(f"duplicate sampling pool: {key}")
                result[key] = float(number)
        except (ValueError, TypeError) as exc:
            raise ValueError("sampling weights must be pool=weight comma-separated pairs") from exc
    elif isinstance(value, dict):
        result = dict(value)
    else:
        raise ValueError("sampling weights must be a mapping or pool=weight pairs")
    if not result or set(result) - set(DEFAULT_WEIGHTS):
        raise ValueError(f"sampling pool names must be among {tuple(DEFAULT_WEIGHTS)}")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or v < 0 for v in result.values()):
        raise ValueError("sampling weights must be finite nonnegative numbers")
    result = {key: float(result[key]) for key in DEFAULT_WEIGHTS if result.get(key, 0) > 0}
    if not result or not math.isfinite(sum(result.values())):
        raise ValueError("at least one finite positive sampling weight is required")
    return result


def combined_release_root(root):
    root = Path(root).expanduser()
    return all((root / name / "data").is_dir() for name in ("datax-open", "datax-close"))


def release_pools(root, weights):
    """Discover paths using stat only; no category-name blacklist or content scan."""
    root = Path(root).expanduser().resolve()
    if not root.is_dir():
        raise ValueError("datax sampling requires an Open/Close release directory")
    releases = {name: root / name / "data" for name in ("datax-open", "datax-close")}
    if root.name in releases and (root / "data").is_dir():
        releases[root.name] = root / "data"
    elif root.name == "data" and root.parent.name in releases:
        releases[root.parent.name] = root
    open_data, close_data = releases["datax-open"], releases["datax-close"]
    directories = {
        "code": [open_data / "code"],
        "periodicals": [open_data / "periodicals"],
        "wiki": [open_data / "wiki"],
        "books": [open_data / "books", close_data / "books"],
        "open_qa": [open_data / "qa"],
        "close_qa": [close_data / "qa"],
        "close_cot": [close_data / "qa"],
    }
    pools = {}
    for name in weights:
        paths = sorted({p for directory in directories[name] for p in directory.rglob("*.jsonl")
                        if p.is_file()}, key=str)
        if not paths:
            raise ValueError(f"sampling pool {name!r} has no JSONL files under {root}; "
                             "provide both releases or explicitly choose available weights")
        pools[name] = paths
    return pools


def matches_pool(name, record):
    if name in {"code", "periodicals", "wiki", "books"}:
        if "text" not in record or "messages" in record:
            raise ValueError(f"{name} expects a text record")
        return True
    if "messages" not in record or "text" in record:
        raise ValueError(f"{name} expects a messages record")
    if name == "open_qa":
        return True
    # Only assistant content, not question text or directory names, determines CoT.
    is_cot = any(
        message.get("role") == "assistant"
        and isinstance(message.get("content"), str)
        and "<think>" in message["content"]
        and "</think>" in message["content"].split("<think>", 1)[1]
        for message in record["messages"]
    )
    return is_cot if name == "close_cot" else not is_cot


class DataXMixtureLoader(PretrainDataLoader):
    """One pool per global batch, scheduled by its supervised-token deficit.

    The trainer MUST call commit_batch(global_loss_tokens) after optimizer.step().
    Scheduling/cursor changes are committed only then, including the last step.
    """
    def __init__(self, tokenizer, root, *, sampling_weights=None, load_bytes=LOAD_BYTES, **kwargs):
        super().__init__(tokenizer, root, **kwargs)
        if self.batch_size < 1 or self.num_workers < 1:
            raise ValueError("batch_size and num_workers must be positive")
        if isinstance(load_bytes, bool) or not isinstance(load_bytes, int) or load_bytes < 1:
            raise ValueError("load_bytes must be a positive integer")
        self.weights = parse_sampling_weights(sampling_weights)
        self.paths = release_pools(root, self.weights)
        self.names = list(self.weights)
        # Deterministic tie breaking ensures all pools are offered early.
        random.Random(self.seed).shuffle(self.names)
        total = sum(self.weights.values())
        self.budgets = {name: int(load_bytes * (weight / total))
                        for name, weight in self.weights.items()}
        if min(self.budgets.values()) < 1:
            raise ValueError("load_bytes is too small to give each enabled pool a byte budget")
        # Assign rounding remainder without exceeding the total budget.
        self.budgets[self.names[0]] += load_bytes - sum(self.budgets.values())
        self.load_bytes = load_bytes
        manifest = {}
        for name, paths in self.paths.items():
            manifest[name] = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths]
            random.Random(f"{self.seed}:{name}:files").shuffle(paths)
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is not None:
            # Include merges, normalizer, added-token behavior, etc., not only vocabulary.
            tokenizer_config = backend.to_str()
        else:
            vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else None
            tokenizer_config = json.dumps(vocab, sort_keys=True)
        tokenizer_hash = hashlib.sha256(tokenizer_config.encode()).hexdigest()
        configuration = dict(
            manifest=manifest, weights=self.weights, budgets=self.budgets,
            seed=self.seed, batch_size=self.batch_size, world_size=self.world_size,
            max_seq_len=self.max_seq_len, eos=self.eos_token_id,
            tokenizer=type(tokenizer).__name__, tokenizer_hash=tokenizer_hash,
            # Changing the feature format requires a new state version.
            feature_format="text-prefix-5-10%-128chars;messages-turn-mask-v1",
        )
        self.signature = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
        self.pools = {
            name: {"cursor": {"file": 0, "offset": 0, "record": 0, "cycle": 0},
                   "window": None, "tokens": 0, "steps": 0, "matched_raw_bytes": 0,
                   "windows": 0, "dropped_features": 0}
            for name in self.names
        }
        self._buffers = {}
        self._pending = None
        self.num_batches = 0  # Infinite interleaved stream, not a finite file epoch.
        if self.rank == 0:
            print("[Sampling] weights=" + json.dumps(self.weights) +
                  ", unit=global_loss_tokens, raw_window_budgets=" +
                  json.dumps(self.budgets), flush=True)

    @property
    def distributed(self):
        return self.world_size > 1 and dist.is_initialized()

    def _window_records(self, name, start, stats):
        """Advance one source pass or byte window; shard before encoding.

        Close QA/CoT cursors scan independently, matching records by content.
        Unmatched rows are never cached, but do count towards physical read I/O.
        """
        cursor = deepcopy(start)
        paths = self.paths[name]
        initial_cycle = cursor["cycle"]
        stats.update(end=cursor, raw_bytes=0, matched=0)
        while cursor["cycle"] == initial_cycle:
            path = paths[cursor["file"]]
            with path.open("rb") as handle:
                handle.seek(cursor["offset"])
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        cursor["file"] += 1
                        cursor["offset"] = 0
                        if cursor["file"] == len(paths):
                            cursor["file"] = 0
                            cursor["cycle"] += 1
                        break
                    if not line.strip():
                        cursor["offset"] = handle.tell()
                        continue
                    try:
                        row = json.loads(line)
                        matched = matches_pool(name, row)
                    except (ValueError, TypeError, AttributeError) as exc:
                        raise ValueError(f"{path} at byte {offset}: {exc}") from exc
                    if not matched:
                        cursor["offset"] = handle.tell()
                        continue
                    if len(line) > self.budgets[name]:
                        raise ValueError(f"{path} at byte {offset}: one record exceeds "
                                         f"{name} raw budget {self.budgets[name]}; increase load_bytes")
                    if stats["raw_bytes"] + len(line) > self.budgets[name]:
                        return  # Cursor still points to this unconsumed matching row.
                    cursor["offset"] = handle.tell()
                    ordinal = cursor["record"]
                    cursor["record"] += 1
                    stats["raw_bytes"] += len(line)
                    stats["matched"] += 1
                    if ordinal % self.world_size == self.rank:
                        yield row
                    if stats["raw_bytes"] == self.budgets[name]:
                        return

    def _encode_window(self, name, start):
        stats, rows = {}, []
        records = self._window_records(name, start, stats)
        # Bound pending raw records/futures instead of submitting the whole source.
        def encode(record):
            ids, labels = self._encode(self._to_sample(record))
            count = sum(t != IGNORE_INDEX for t in labels[1:])
            return (ids, labels) if count else None

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            pending = deque()
            try:
                for record in records:
                    pending.append(pool.submit(encode, record))
                    if len(pending) >= self.num_workers * 2:
                        row = pending.popleft().result()
                        if row is not None:
                            rows.append(row)
                while pending:
                    row = pending.popleft().result()
                    if row is not None:
                        rows.append(row)
            finally:
                records.close()
                for future in pending:
                    future.cancel()
        rows.sort(key=lambda row: len(row[0]))
        batches = [rows[i:i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
        rng = random.Random(f"{self.seed}:{name}:{json.dumps(start, sort_keys=True)}")
        rng.shuffle(batches)
        return batches, stats

    def _common_window(self, name, start):
        batches, stats, error = [], {}, None
        try:
            batches, stats = self._encode_window(name, start)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        if self.distributed:
            # A rank-local parse/tokenization failure must fail ALL ranks, not hang.
            errors = [None] * self.world_size
            dist.all_gather_object(errors, error)
            error = next((e for e in errors if e is not None), None)
        if error:
            raise ValueError(f"loading sampling pool {name}: {error}")
        common = len(batches)
        dropped = 0
        if self.distributed:
            device = "cuda" if dist.get_backend() == "nccl" else "cpu"
            count = torch.tensor(common, dtype=torch.int64, device=device)
            dist.all_reduce(count, op=dist.ReduceOp.MIN)
            common = int(count.item())
            dropped = sum(len(b) for b in batches[common:])
            lost = torch.tensor(dropped, dtype=torch.int64, device=device)
            dist.all_reduce(lost)
            dropped = int(lost.item())
        return batches[:common], stats, dropped

    def _ensure_pool(self, name):
        state = self.pools[name]
        if name in self._buffers:
            return
        if state["window"] is not None:
            window = state["window"]
            batches, stats, _ = self._common_window(name, state["cursor"])
            if (stats["end"] != window["end"] or len(batches) != window["batches"]
                    or stats["raw_bytes"] != window["raw_bytes"]):
                raise ValueError(f"cannot reproduce saved sampling window for {name}")
            self._buffers[name] = batches
            return
        initial_cycle = state["cursor"]["cycle"]
        while True:
            start = deepcopy(state["cursor"])
            if self.rank == 0:
                print(f"[Sampling read] pool={name}, budget_bytes={self.budgets[name]:,}, "
                      f"cycle={start['cycle']}, file={start['file']}, "
                      f"byte_offset={start['offset']}", flush=True)
            batches, stats, dropped = self._common_window(name, start)
            state["matched_raw_bytes"] += stats["raw_bytes"]
            state["windows"] += 1
            state["dropped_features"] += dropped
            if self.rank == 0:
                print(f"[Sampling load] pool={name}, cycle={start['cycle']}, "
                      f"raw_bytes={stats['raw_bytes']:,}, matched_records={stats['matched']:,}, "
                      f"common_batches={len(batches)}, dropped_rank_tail={dropped}", flush=True)
            if batches:
                state["window"] = dict(end=deepcopy(stats["end"]), batches=len(batches),
                                       index=0, raw_bytes=stats["raw_bytes"])
                self._buffers[name] = batches
                return
            state["cursor"] = deepcopy(stats["end"])
            # Scan up to a full additional pass if a partial pass ends empty.
            if state["cursor"]["cycle"] > initial_cycle + 1 or (
                start["file"] == 0 and start["offset"] == 0
                and state["cursor"]["cycle"] > initial_cycle
            ):
                raise ValueError(f"sampling pool {name} has no common usable batches; "
                                 "check CoT classification, masks, context length, and rank count")

    def __iter__(self):
        try:
            while True:
                if self._pending is not None:
                    raise RuntimeError("call commit_batch after optimizer.step before requesting another batch")
                name = min(self.names, key=lambda key:
                           Fraction(self.pools[key]["tokens"]) / Fraction(str(self.weights[key])))
                self._ensure_pool(name)
                window = self.pools[name]["window"]
                batch = self._collate(self._buffers[name][window["index"]])
                batch["sampling_pool"] = name
                self._pending = name
                yield batch
        finally:
            # A yielded but uncommitted batch must be replayed, not silently skipped.
            self._pending = None
            self._buffers.clear()

    def commit_batch(self, global_loss_tokens):
        if self._pending is None or global_loss_tokens <= 0:
            raise ValueError("commit_batch requires a pending batch with positive supervised tokens")
        state = self.pools[self._pending]
        state["tokens"] += int(global_loss_tokens)
        state["steps"] += 1
        state["window"]["index"] += 1
        if state["window"]["index"] == state["window"]["batches"]:
            state["cursor"] = deepcopy(state["window"]["end"])
            state["window"] = None
            del self._buffers[self._pending]
        self._pending = None

    def sampling_stats(self):
        counts = {name: self.pools[name]["tokens"] for name in self.weights}
        total = sum(counts.values())
        return {
            "sampling_loss_tokens": counts,
            "sampling_shares": {name: count / total if total else 0 for name, count in counts.items()},
            "sampling_cycles": {name: self.pools[name]["cursor"]["cycle"] for name in self.weights},
        }

    def state_dict(self):
        if self._pending is not None:
            raise RuntimeError("sampling state must be saved after committing the optimizer step")
        return deepcopy(dict(version=1, signature=self.signature, pools=self.pools))

    def load_state_dict(self, state):
        if state.get("version") != 1 or state.get("signature") != self.signature:
            raise ValueError("sampling state is incompatible with data files, weights, tokenizer, "
                             "seed, batch/world size, or max_seq_len; use --reset-sampling-state "
                             "only if intentionally starting a new sampling schedule")
        if set(state["pools"]) != set(self.pools):
            raise ValueError("sampling state pool names do not match")
        self.pools = deepcopy(state["pools"])
        self._buffers.clear()
        self._pending = None
