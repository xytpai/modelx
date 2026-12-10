"""Real DDP sampling, global loss-token accounting, and exact cursor resume."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


def launch(root, mode, nproc=2):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TOKENIZERS_PARALLELISM="false",
               CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="", ROCR_VISIBLE_DEVICES="")
    result = subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
         str(Path(__file__).resolve()), str(root), mode],
        env=env, text=True, capture_output=True, timeout=180,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    return result


@pytest.mark.parametrize("nproc", [2, 8])
def test_token_mixture_multi_rank_and_midwindow_resume(tmp_path, nproc):
    result = launch(tmp_path, "train", nproc=nproc)
    logs = [json.loads(line) for line in result.stdout.splitlines() if line.startswith('{"step"')]
    assert [row["step"] for row in logs] == [7,14,21,28,35]
    assert all(abs(sum(row["sampling_shares"].values()) - 1) < 1e-12 for row in logs)
    reports = [json.loads((tmp_path/f"rank-{r}.json").read_text()) for r in range(nproc)]
    assert all(report == reports[0] for report in reports)
    assert reports[0]["steps"] == 35 and reports[0]["resume_exact"]


@pytest.mark.parametrize("mode", ["empty-rank", "parse-error"])
def test_pool_failure_is_reported_on_all_ranks_without_hanging(tmp_path, mode):
    launch(tmp_path, mode)


def worker(root, mode):
    sys.path.insert(0, str(ROOT))
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP
    from dataloader import DataXMixtureLoader, IGNORE_INDEX
    from model import ModelArgs, Transformer
    from test_task_weights import make_release, Tokenizer
    import train

    dist.init_process_group("gloo", timeout=timedelta(seconds=60))
    rank = dist.get_rank()
    world = dist.get_world_size()
    try:
        data = root/"release"
        if rank == 0:
            make_release(data, count=10)
            if mode != "train":
                path = data/"datax-close/data/qa/mixed.jsonl"
                records = [{
                    "meta": {"train_turns_mask": [False, i % 2 == 0]},
                    "messages": [{"role":"user","content":"Q"},
                                 {"role":"assistant","content":"A"}],
                } for i in range(4)]
                if mode == "parse-error":
                    # Only rank 1 encodes this invalid payload: both ranks must fail.
                    records[1]["messages"][1]["loss"] = True
                path.write_text("".join(json.dumps(r)+"\n" for r in records))
        dist.barrier()

        def new_loader():
            return DataXMixtureLoader(
                Tokenizer(), data, max_seq_len=128, num_workers=1,
                load_bytes=60000, rank=rank, world_size=world,
                **({"sampling_weights":"close_qa=1"} if mode != "train" else {}),
            )

        if mode != "train":
            instance = new_loader()
            try:
                next(iter(instance))
            except ValueError as exc:
                if mode == "empty-rank":
                    assert "no common usable batches" in str(exc)
                else:
                    assert "role/content only" in str(exc)
            else:
                raise AssertionError("bad pool must fail on every rank")
            return

        torch.manual_seed(15)
        args = ModelArgs(name="tiny", dim=16, n_layers=1, n_heads=2, n_kv_heads=1,
                         head_dim=8, vocab_size=128, ffn_type="dense", intermediate_size=24,
                         num_experts=0, num_activated_experts=0, max_seq_len=128)
        model = DDP(Transformer(args), broadcast_buffers=False)
        instance = new_loader()
        step, value = train.train(
            model, instance, torch.optim.SGD(model.parameters(),lr=.01),
            output=root/"checkpoints", max_steps=21, log_interval=7, save_interval=21,
        )
        assert step == 21
        state = instance.state_dict()
        peers = [None] * world
        dist.all_gather_object(peers, state)
        assert all(peer == peers[0] for peer in peers)
        assert all(value > 0 for value in instance.sampling_stats()["sampling_loss_tokens"].values())
        _, _, saved = train.load_checkpoint(root/"checkpoints")
        assert saved["progress"]["data_state"] == state

        def trace(loader, steps):
            it = iter(loader)
            out = []
            try:
                for _ in range(steps):
                    batch = next(it)
                    names = [None] * world
                    dist.all_gather_object(names, batch["sampling_pool"])
                    assert all(name == names[0] for name in names)
                    out.append((batch["sampling_pool"], batch["input_ids"].tolist(),
                                batch["labels"].tolist()))
                    counts = (batch["labels"][:,1:] != IGNORE_INDEX).sum()
                    dist.all_reduce(counts)
                    loader.commit_batch(int(counts))
            finally:
                it.close()
            return out

        expected = trace(instance, 30)
        restored = new_loader()
        restored.load_state_dict(state)
        assert trace(restored, 30) == expected
        assert restored.state_dict() == instance.state_dict()

        # Actual train() restores the checkpoint state too, not just direct loader API.
        resumed = new_loader()
        step, value = train.train(
            model, resumed, torch.optim.SGD(model.parameters(),lr=.01),
            output=root/"checkpoints", max_steps=35, log_interval=7, save_interval=35,
            progress=saved["progress"], loss_history=saved["loss_history"],
        )
        assert step == 35 and torch.isfinite(torch.tensor(value))
        peers = [None] * world
        dist.all_gather_object(peers, resumed.state_dict())
        assert all(peer == peers[0] for peer in peers)
        for parameter in model.parameters():
            reference = parameter.detach().clone()
            dist.broadcast(reference,src=0)
            torch.testing.assert_close(reference,parameter,atol=0,rtol=0)
        stats = resumed.sampling_stats()
        _, _, saved = train.load_checkpoint(root/"checkpoints")
        assert saved["progress"]["data_state"] == resumed.state_dict()
        assert saved["progress"]["loss_tokens"] == sum(stats["sampling_loss_tokens"].values())
        (root/f"rank-{rank}.json").write_text(json.dumps({
            "steps": step, "resume_exact": True, "stats": stats,
        }))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    worker(Path(sys.argv[1]), sys.argv[2])
