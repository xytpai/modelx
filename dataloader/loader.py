import hashlib
import random
import sys
import torch
import torch.distributed as dist
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from .utils import find_jsonl_files, load_jsonl_files
except ImportError:
    from utils import find_jsonl_files, load_jsonl_files

IGNORE_INDEX = -100
TEXT_PREFIX_MAX_CHARS = 128


class PretrainDataLoader:
    def __init__(self, tokenizer, root, batch_size=1, max_seq_len=None, seed=42, num_workers=16, rank=0, world_size=1):
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        self.tokenizer = tokenizer
        self.root = root
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.num_workers = num_workers
        self.rank = rank
        self.world_size = world_size
        self.eos_token_id = int(tokenizer.eos_token_id)
        self.epoch = 0
        self.num_batches = 0
        self._load_round = 0  # Separate from epoch, which train.py sets to global step.

    def set_epoch(self, epoch):
        self.epoch = epoch
    
    def _messages_to_sample(self, messages, train_turns_mask=None):
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        if train_turns_mask is not None and (
            not isinstance(train_turns_mask, list)
            or len(train_turns_mask) != len(messages)
            or any(type(flag) is not bool for flag in train_turns_mask)
        ):
            raise ValueError("meta.train_turns_mask must contain one boolean per message")
        sample = []
        for index, message in enumerate(messages):
            if (not isinstance(message, dict) or set(message) != {"role", "content"}
                    or not isinstance(message["role"], str)
                    or not isinstance(message["content"], str)):
                raise ValueError(
                    "DataX Open/Close messages must contain string role/content only; "
                    "normalize legacy reasoning_content/loss/tool_calls before training"
                )
            header = ("\n" if index else "") + f"{message['role'].capitalize()}: "
            sample.append((header, False))
            supervise = message["role"] == "assistant" and (
                train_turns_mask is None or train_turns_mask[index]
            )
            # Current CoT already includes <think>...</think> in content.
            # Masked messages stay in context, but contribute no target tokens.
            sample.append((message["content"], supervise))
        return sample

    def _text_to_sample(self, record):
        # Keep text distinct from conversation segments: encode once, mask by token.
        # DataX already includes its context; do not duplicate meta or add QA.
        text = record["text"]
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        return text

    def _to_sample(self, record):
        if "messages" in record:
            meta = record.get("meta") or {}
            if record.get("tools") or meta.get("tools"):
                raise ValueError("tool definitions are not part of the DataX Open/Close role/content schema")
            return self._messages_to_sample(record["messages"], meta.get("train_turns_mask"))
        elif "text" in record:
            return self._text_to_sample(record)
        else:
            raise ValueError(f"Unsupported record type: {record}")

    def _encode(self, sample):
        """
        Return (ids, labels). Raw text uses a 5%-10% context-only token prefix,
        capped at 128 original characters (no 20-token minimum). The suffix is
        supervised. Conversation prompts/disabled turns/role headers are -100;
        enabled assistant content is supervised. Final EOS
        follows the last segment's supervision flag. Training shifts targets once.
        
        sample = [
            ("User: ", False),
            ("问", False),
            ("\nAssistant: ", False),
            ("答", True),
        ]
        
        Returns:
        (
            [85, 115, 101, 114, 58, 32, 38382, 10, 65, 115, 115, 105, 115, 116, 97, 110, 116, 58, 32, 31572, 0],
            [-100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, -100, 31572, 0],
        )
        """
        raw_text = sample if isinstance(sample, str) else None
        if raw_text is not None:
            sample = [(raw_text, True)]
        ids, labels = [], []
        offsets = None
        for text, train_on_text in sample:
            if raw_text is not None and len(raw_text) > TEXT_PREFIX_MAX_CHARS:
                # Encode the whole text once. Offsets cap by characters without
                # splitting/re-encoding text and changing BPE tokens at the boundary.
                try:
                    encoded = self.tokenizer(
                        text, add_special_tokens=False, return_offsets_mapping=True,
                    )
                except (TypeError, NotImplementedError) as exc:
                    raise ValueError(
                        "text longer than 128 characters requires a tokenizer "
                        "supporting return_offsets_mapping (e.g. the default fast tokenizer)"
                    ) from exc
                tokens = [int(token) for token in encoded["input_ids"]]
                offsets = encoded["offset_mapping"]
                if len(offsets) != len(tokens):
                    raise ValueError("tokenizer offsets must align with input_ids")
            else:
                tokens = [int(token) for token in self.tokenizer.encode(text, add_special_tokens=False)]
            ids.extend(tokens)
            labels.extend(tokens if train_on_text else [IGNORE_INDEX] * len(tokens))
        text_tokens = len(ids)  # Exclude the appended EOS from the prefix ratio.
        ids.append(self.eos_token_id)
        labels.append(self.eos_token_id if sample and sample[-1][1] else IGNORE_INDEX)
        if self.max_seq_len is not None and len(ids) > self.max_seq_len:
            # Drop the tail, keeping token IDs and loss masks aligned.
            ids = ids[:self.max_seq_len]
            labels = labels[:self.max_seq_len]
        if raw_text is not None:
            retained = min(text_tokens, len(ids))
            if retained:
                # Apply AFTER truncation; long originals must not mask the whole window.
                # Sample 5%-10% of retained text tokens, with no 20-token minimum.
                low = max(1, (retained + 19) // 20)
                high = max(low, retained // 10)
                digest = hashlib.blake2b(raw_text.encode("utf-8"), digest_size=8).digest()
                rng = random.Random(self.seed ^ int.from_bytes(digest, "big"))
                prefix = rng.randint(low, high)
                if offsets is not None:
                    # A token straddling character 128 belongs to the target suffix.
                    for index, (_, end) in enumerate(offsets[:prefix]):
                        if end > TEXT_PREFIX_MAX_CHARS:
                            prefix = index
                            break
                labels[:prefix] = [IGNORE_INDEX] * prefix
        return ids, labels

    def _collate(self, rows):
        batch_size = len(rows)
        width = max(len(ids) for ids, _ in rows)
        width = ((width + 127) // 128) * 128
        if self.max_seq_len is not None:
            width = min(width, self.max_seq_len)
        input_ids = torch.full((batch_size, width), self.eos_token_id, dtype=torch.long)
        labels = torch.full((batch_size, width), IGNORE_INDEX, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, width), dtype=torch.long)
        for index, (ids, targets) in enumerate(rows):
            length = len(ids)
            input_ids[index, :length] = torch.tensor(ids)
            labels[index, :length] = torch.tensor(targets)
            attention_mask[index, :length] = 1
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }

    def __iter__(self):
        jsonl_files = find_jsonl_files(self.root, load_round=self._load_round)
        self._load_round += 1
        if self.rank == 0:
            raw_bytes = sum(path.stat().st_size for path in jsonl_files)
            print(f"[Rank0] Load round={self._load_round}: files={len(jsonl_files)}, "
                  f"raw_bytes={raw_bytes:,}, raw_GB={raw_bytes / 1e9:.3f}", flush=True)
        records = load_jsonl_files(jsonl_files, self.num_workers, self.rank, self.world_size)

        def _encode_record(record):
            return self._encode(self._to_sample(record))
        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = {
                pool.submit(_encode_record, record): index
                for index, record in enumerate(records)
            }
            encoded = [None] * len(records)
            # One terminal line, owned by rank 0; no control codes in log files.
            with tqdm(
                as_completed(futures), total=len(futures),
                desc="Encoding (rank 0)", unit="sample",
                leave=True, dynamic_ncols=True, mininterval=0.5,
                disable=self.rank != 0 or not sys.stderr.isatty(),
            ) as progress:
                for future in progress:
                    encoded[futures[future]] = future.result()

        # Fully masked/truncated records have no next-token target (CE would be NaN).
        encoded = [row for row in encoded if any(t != IGNORE_INDEX for t in row[1][1:])]
        del records, futures
        encoded.sort(key=lambda row: len(row[0]))
        batches = [
            encoded[start:start + self.batch_size]
            for start in range(0, len(encoded), self.batch_size)
        ]
        self.num_batches = len(batches)

        counts = [len(encoded), sum(len(ids) for ids, _ in encoded)]
        distributed = self.world_size > 1 and dist.is_initialized()
        if distributed:
            device = "cuda" if dist.get_backend() == "nccl" else "cpu"
            counts = torch.tensor(counts, dtype=torch.int64, device=device)
            dist.all_reduce(counts)
            counts = counts.tolist()
        if self.rank == 0:
            scope = "Total" if distributed or self.world_size == 1 else "Rank 0 shard"
            print(f"[Data] {scope}: samples={counts[0]:,}, tokens={counts[1]:,} "
                  "(after truncation, no padding)", flush=True)

        random.Random(self.seed + self.epoch).shuffle(batches)
        for rows in batches:
            yield self._collate(rows)


if __name__ == "__main__":
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    loader = PretrainDataLoader(tokenizer, "../data/qa", batch_size=2, max_seq_len=8192)
    for batch in loader:
        print(batch["input_ids"].shape, batch["labels"].shape)
        break
