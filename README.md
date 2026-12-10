# ModelX

Model architecture, training, and inference code, separated from
[DataX Open](https://huggingface.co/datasets/xytpai/datax-open) and
[DataX Close](https://huggingface.co/datasets/xytpai/datax-close).

This repository contains the model/training code, not datasets or trained
weights. The loader targets the current DataX Open/Close text and conversation
schemas; model architecture and checkpoint formats are unchanged.

## Layout

- `model/`: Transformer architecture and model presets.
- `dataloader/`: JSONL loading, sequence construction, and loss masking.
- `train.py`: training, distributed execution, and checkpoint handling.
- `infer.py`: inference from a trained checkpoint.
- `tests/`: existing model, loader, training, inference, and utility tests.
- `scripts/fetch_inst.py`: legacy optional Tulu importer, retained unchanged.

## Models

| Preset | Architecture | Parameters | Layers | Hidden size |
| --- | --- | ---: | ---: | ---: |
| `2B` (default) | Dense SwiGLU | 1.588B | 20 | 2048 |
| `7B` | Dense SwiGLU | 7.420B | 32 | 4096 |
| `13B` | MoE, 8 experts / top-2 | 12.713B total | 36 | 3072 |

Presets default to a 4096-token context and a 152064-entry vocabulary.
The training example explicitly requests **8192 tokens** for a fresh run.
Legacy default checkpoint paths remain `checkpoints/datax-<model>` for
compatibility. Use explicit output/checkpoint paths if preferred.

## External data

This repository contains **no training data**. Current dataset repositories:

- [xytpai/datax-open](https://huggingface.co/datasets/xytpai/datax-open):
  books, wiki, periodicals and code (`text`), plus QA (`messages`).
- [xytpai/datax-close](https://huggingface.co/datasets/xytpai/datax-close):
  books (`text`) and single/multi-turn QA including CoT (`messages`).
  Private access and the relevant data rights are required.

~~~bash
hf download xytpai/datax-open --repo-type dataset --local-dir datax/datax-open
# Authenticate locally with an account that has access to the private dataset.
hf auth login
hf download xytpai/datax-close --repo-type dataset --local-dir datax/datax-close
(cd datax/datax-open && sha256sum -c SHA256SUMS)
(cd datax/datax-close && sha256sum -c SHA256SUMS)
~~~

`--data-dir` accepts the combined download root (`datax/` above), either dataset
repository, a `data/` or subset directory, or a single JSONL file. Recognized
repository/download roots load **only published `data/` trees**, not build
archives, indexes, licenses or maintenance files. No category names (including
`agent` or `cot`) are blacklisted; payload schema determines how a record loads.

- **Text continuation only:** encode `text` exactly once as stored, including
  book titles, author/chapter context, Markdown and code fences. No extra metadata,
  instruction or role wrapper. After truncation, choose the first **5%-10% of
  retained text tokens** as context, then **cap that prefix at 128 original
  characters** (not 128 tokens). There is **no 20-token minimum**. Only the prefix
  labels are `-100`; the remaining suffix and EOS (if retained) are supervised.
  EOS is excluded from the ratio. The split is deterministic from the text and
  training seed, independent of rank/thread scheduling. The character cap uses
  tokenizer offsets and rounds down to a whole-token boundary: a token crossing
  character 128 stays a target. Thus the cap may reduce the prefix below 5%.
  Long text requires offset-mapping support (provided by the default fast Qwen
  tokenizer); no substring re-encoding or approximate token/character conversion
  is used. Very short texts use at least one context token before the cap; samples
  with no next-token targets are skipped. All original input tokens are retained
  up to the existing sequence-length truncation, with one causal target shift.
  **This percentage/128-character rule never applies to `messages` conversations.**
- **Conversations:** preserve message order and every string `role/content`.
  Retain the existing `User:/Assistant:` role template used by chat inference.
  Supervise assistant content only. If `meta.train_turns_mask` is present, it
  must be a boolean list aligned with **all messages**; disabled turns remain
  context but contribute no loss. The final EOS follows the final turn's mask.
- **CoT:** current Close QA already stores `<think>...</think>` inside
  `assistant.content`. Do not wrap it again or reconstruct legacy
  `reasoning_content`. Legacy message fields / nonempty tool definitions are
  rejected explicitly rather than silently discarded; this is not a tool-agent
  serializer. Other metadata is never added to model input.

### Token-weighted sampling (combined Open/Close root)

For a combined download root, `--sampling auto` (the default) selects the DataX
mixture. `--sampling datax` selects it explicitly. It interleaves seven pools:

| Pool / flag name | Source | Target supervised-token share |
| --- | --- | ---: |
| `code` | Open code | 30% |
| `periodicals` | Open periodicals | 25% |
| `wiki` | Open wiki | 15% |
| `books` | Open + Close books (one pool) | 10% |
| `open_qa` | Open QA | 5% |
| `close_qa` | Close ordinary QA/instructions/multi-turn | 12% |
| `close_cot` | Close QA with paired `<think>...</think>` in assistant content | 3% |

Close QA/CoT is classified **per record**, never guessed from a shard filename.
Each global batch uses one pool on every DDP rank. The next batch comes from the
pool with the lowest `consumed_global_loss_tokens / weight`. After a successful
optimizer step, its counter increases by the actual global number of nonmasked
shifted labels, **after truncation**. Thus weights specify long-run supervised
token shares, not row repetition, batch frequency or file-size shares. Finite
batches cause short-term deviations. Each enabled pool is offered within the
first seven batches; unavailable/unsupervisable pools fail explicitly instead of
silently changing the requested mixture.

All pools share a **4 GB raw-window budget**, split as 1.20 / 1.00 / 0.60 / 0.40 /
0.20 / 0.48 / 0.12 GB in the table's order. These byte budgets limit buffering;
they do not determine the training ratio. Each pool refills independently when
its window is consumed. JSONL is read incrementally from file/byte cursors, with
bounded tokenization work queues, so no full-shard JSON list is loaded. Only a
rank's own encoded features are retained. An individual record larger than its
pool budget fails explicitly; records are never split or silently dropped for
size. Decoded Python/features can consume much more RAM than the raw-byte budget.

Files within each pool have a deterministic shuffled order. Books Open/Close
share one traversal rather than assigning a large weight to the small Close
book set. Close ordinary QA and CoT currently scan their shared source separately:
unmatched records are not cached, but the physical disk reads can exceed the
matched-record buffer budget. This does not rewrite or duplicate the datasets.
Window-local batches are length-grouped/shuffled; DDP uses the minimum local
batch count, logging any discarded rank-tail features.

Rank 0 logs pool/window loads and, at each training log interval:
`sampling_loss_tokens`, `sampling_shares`, and `sampling_cycles`. New checkpoints
store **per-pool file/byte cursors, position inside each window, source cycle and
committed token counters** in `progress.data_state`. Resume reconstructs only
the saved active windows, not the entire dataset, and continues from the saved
batch positions. Old checkpoints without mixture state start a new schedule
while retaining model weights and global training progress. The sampling token
counters start from that switch, not from all historical training.

An exact sampling-state resume requires unchanged files (paths/sizes/mtimes),
sampling weights, tokenizer,
seed, batch size, GPU count and context length. Incompatible state fails rather
than resetting silently. To intentionally change those sampling settings use
`--reset-sampling-state` (weights/global training progress still resume).
The AdamW optimizer remains freshly initialized on resume as before.

Override only when needed, using nonnegative relative weights (zero/omitted
pools are disabled; all enabled pools must exist), for example:

~~~bash
--sampling datax \
--sampling-weights code=30,periodicals=25,wiki=15,books=10,open_qa=5,close_qa=12,close_cot=3
~~~

### Sequential compatibility mode

`--sampling sequential` retains the original 4 GB file-group rotation. `auto`
also uses this for a single file, subset or noncombined directory, unless
`--sampling-weights` is supplied. Unlike the mixture, sequential rotation does
not guarantee QA in each group or save its cursor; it starts at group one after
restart. It uses `stat`, not a line-count prescan, and an oversized file loads
alone. Both modes load only published `data/` for recognized release roots.

Sequences exceeding `max_seq_len` remain tail-truncated (no packing/windowing).
Records with no supervised next-token targets are skipped; an empty DDP pool
fails on all ranks. The releases contain longer records; 8192 is a recommendation,
not a hard maximum. No source data is modified.

## Training

Run from the repository root. Example: 8-GPU DDP, **8192-token context**,
batch size 1 per GPU (8 globally). Adjust GPU count, batch size and context length to available
memory; this example is not a memory benchmark.

~~~bash
OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
torchrun --standalone --nproc-per-node=8 train.py \
  --model 2B --steps 1000000 --batch-size 1 --max-seq-len 8192 \
  --data-dir /mnt/data/yuxu/datax-full-20261210 --sampling datax --num-workers 16 --lr 3e-4 \
  --output-dir checkpoints/datax-2B \
  --log-interval 100 --save-interval 2000 --keep-checkpoints 1
~~~

`data/` is an externally prepared local dataset directory, not included in this
repository. Set `--data-dir` to your actual data location if different.
Both Open and Close participate in the weighted mixture within a shared 4 GB
raw-window budget. Long text/CoT is subject to the 8192-token tail truncation
in this example. For startup
diagnostics, use `--log-interval 1` to see the first optimizer step.

A fresh output directory trains from random initialization. Existing checkpoints
resume weights and progress with a fresh AdamW optimizer. `--steps` is the
cumulative optimizer-step target. On resume, model configuration (including
`max_seq_len`) comes from the checkpoint: `--max-seq-len 8192` does **not** override
an existing 4096-token run. Training and inference both use
`checkpoints/datax-2B`. Check its saved `config.json` before resuming: reusing this
directory does not change the saved context length, and existing checkpoints
are not automatically rewritten.

Training uses BF16 autocast and FP32 parameters; each DDP rank holds a full
model and optimizer. There is no parameter sharding or activation checkpointing.
The example saves every 2000 steps and retains the newest checkpoint.

## Inference

Run from the repository root after training has saved a checkpoint:

~~~bash
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "Hello, please introduce yourself"
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "你好，请介绍一下自己。"
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "1+1="
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "我为什么是我?"
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "世界上最高的是什么山"
python3 infer.py --checkpoint checkpoints/datax-2B --prompt "世界上最可怕的物种是啥？并说明为啥可怕"
~~~

The inference examples load `checkpoints/datax-2B`, matching the training
example. `--model 2B` alone selects the same directory; use `--checkpoint`
to select another path.
Use `--temperature 0.7` for sampling or `--max-new-tokens 256` to change the
generation budget. Decoding is greedy by default; there is no KV cache.

## Tests

~~~bash
python3 -m pytest -q
~~~

## License

MIT; see `LICENSE`. Data and pretrained tokenizer licenses are separate.
