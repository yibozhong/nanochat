"""Read-only FW diagnostic using a held-out FineWeb-Edu shard and CPython files.

Run from the source root in the locked packed-worker environment. The scratch
parent holds data/, tokenizer/, 013_00000.parquet and the two <run_id>.pt files.
"""
import json
import random
import re
import statistics
import sys
import sysconfig
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn.functional import linear

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, build_connection_model
from nanochat.depth_fw_ce import ntp
from nanochat.packed_training import PackedData, json_write, seed_all
from nanochat.tokenizer import RustBPETokenizer

ROOT = Path("..")
OUT = ROOT / "results"
L, C, HALF, BS = 2048, 256, 1024, 8
JOINT, ADAPTER = "e3f5f269", "483a37a4"
DEV = {JOINT: 3.27491397, ADAPTER: 3.26895422}
MATH = re.compile(
    r"\b(?:algebra|arithmetic|calculus|theorem|lemma|proof|trigonometry|"
    r"geometry|geometric|vector|polynomial|matrix|matrices|linear|quadratic|"
    r"equation|inequality|inequalitie|integral|derivative|differentiation|"
    r"coefficient|variable|exponent|denominator|numerator|integer|fraction|"
    r"slope|triangle|radius|radian|multiplication|probability|logarithm|"
    r"function|factorial|cosine|sine|parabola|prime number|square root)s?\b", re.I)
CORE = re.compile(
    r"\b(?:algebra|arithmetic|calculus|theorem|trigonometry|geometry|polynomial|"
    r"quadratic|equation|denominator|numerator|integer|fraction|radian|"
    r"logarithm|factorial|cosine|parabola|prime number|square root)s?\b", re.I)


def math_prose(text):
    if not CORE.search(text):
        return False
    hits = MATH.findall(text.lower())
    return len(hits) >= 15 and len({s.rstrip("s") for s in hits}) >= 5


def samples(data):
    rng = random.Random(42)
    tok = RustBPETokenizer.from_directory(ROOT / "tokenizer")
    bos = tok.get_bos_token_id()
    assert bos == data.bos_token_id == 32759
    pf = pq.ParquetFile(ROOT / "013_00000.parquet")
    # The native dev and test loader read groups 0 through 4 at most.
    groups = list(range(5, pf.num_row_groups))
    rng.shuffle(groups)
    long, short, math = [], [], []
    pending = []
    scanned = 0
    for rg in groups:
        texts = pf.read_row_group(rg, columns=["text"])["text"].to_pylist()
        scanned += len(texts)
        remaining = len(long) < 256 or len(short) < 256
        chosen = []
        for row, text in enumerate(texts):
            if not text:
                continue
            # Once the general groups are full, tokenize only math candidates.
            is_math = len(text) >= 3500 and math_prose(text)
            if remaining or is_math:
                chosen.append((row, text[:30000], is_math))
        if not chosen:
            continue
        ids = tok.encode([t for _, t, _ in chosen], prepend=bos, num_threads=2)
        for (row, _, is_math), seq in zip(chosen, ids):
            ref = [rg, row]
            if len(seq) >= L + 1:
                dest = math if is_math else long
                if len(dest) < 256:
                    dest.append((seq[:L + 1], ref))
            elif 193 <= len(seq) <= 513 and len(short) < 256:
                pending.append((seq, ref))
                if sum(len(s) for s, _ in pending) >= L + 1:
                    short.append((sum([s for s, _ in pending], [])[:L + 1],
                                  [ref for _, ref in pending]))
                    pending.clear()
        if min(len(long), len(short)) == 256 and len(math) >= 128:
            break
    # One source file per code row, no package dependencies or generated tables.
    std = Path(sysconfig.get_path("stdlib"))
    files = [p for p in sorted(std.rglob("*.py"))
             if not set(p.relative_to(std).parts) & {
                 "test", "tests", "site-packages", "dist-packages", "encodings",
                 "ensurepip", "lib2to3", "idlelib", "venv", "turtledemo"}
             and p.stat().st_size >= 4500]
    rng.shuffle(files)
    code = []
    for p in files:
        text = p.read_text(encoding="utf-8", errors="replace")[:30000]
        seq = tok.encode(text, prepend=bos)
        if len(seq) >= L + 1:
            code.append((seq[:L + 1], str(p.relative_to(std))))
        if len(code) == 128:
            break
    print("Sources", pf.num_row_groups, scanned, len(long), len(short), len(math), len(code))
    assert len(long) == len(short) == 256 and len(code) >= 8 and len(math) >= 8
    manifest = dict(python=sys.version, scanned=scanned, documents={})
    rows = {}
    for key, group in (("long", long), ("short", short), ("math", math), ("python", code)):
        group = group[:128] if key == "math" else group
        manifest["documents"][key] = [ref for _, ref in group]
        rows[key] = np.asarray([s for s, _ in group], dtype=np.int64)
        assert rows[key].shape == (len(group), L + 1)
        assert (rows[key][:, 0] == bos).all()
    json_write(OUT / "selection.json", manifest)
    # Matched prefix intervention. Both conditions place a BOS at position
    # 1024. Only the first 1024 tokens change. Pair i and i^1 exchange prefixes.
    rng.shuffle(long)
    same = np.asarray([s for s, _ in long], dtype=np.int64)
    same[:, HALF] = bos
    switched = same.copy()
    switched[:, :HALF] = same[np.arange(len(same)) ^ 1, :HALF]
    assert np.array_equal(same[:, HALF:], switched[:, HALF:])
    rows.update(same=same, switched=switched)
    json_write(OUT / "pairs.json", [ref for _, ref in long])
    return rows


def load(run):
    ck = torch.load(ROOT / f"{run}.pt", map_location="cpu", mmap=True, weights_only=False)
    assert ck["step"] == 30518 and ck["run_id"] == run
    cfg = ConnectionConfig.from_checkpoint(ck["config"])
    assert cfg.post_fw and cfg.depth_fw_chunk == C and cfg.post_fw_identity_qo
    assert cfg.post_fw_adapter == (run == ADAPTER) and cfg.fw_adapter_mode == "online"
    model = build_connection_model(cfg).prepare(compile_blocks=False)
    model.load_state_dict(ck["model"])
    return model.eval()


def reset_suffix(model, h, x, y, head):
    # Reuse the exact backbone output, positions and Q/O. Only the FW state
    # including momentum is reinitialized at the second BOS.
    state = model.fw.initial(len(x), h.dtype)
    q, rates, beta = model.fw.encode(h, 0)
    losses = []
    for i in range(HALF, L, C):
        end = i + C
        observed = x[:, i+1:end+1] if end < L else None
        loss, state = model._chunk(state, h[:, i:end], q[:, i:end], rates[:, i:end],
                                   beta[:, i:end], head, y[:, i:end], observed, False, False)
        losses.append(loss)
    return torch.cat(losses, dim=1)


def estimate(values):
    return dict(mean=statistics.mean(values), se=statistics.stdev(values) / len(values)**0.5)


@torch.no_grad()
def evaluate(model, group, rows, run):
    paired = group in ("same", "switched")
    means = []
    for i in range(0, len(rows), BS):
        tokens = torch.as_tensor(rows[i:i+BS], device="cuda", dtype=torch.long)
        x, y = tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()
        on, h = model._scan(model.wte(x), x, y, return_backbone=True)
        off = model(x, y, loss_reduction="none", adapt=False)
        assert torch.equal(on[:, :C], off[:, :C])
        if i == 0:
            assert torch.equal(on, model(x, y, loss_reduction="none"))
        head = model.lm_head.weight.to(h.dtype)
        losses = {"on": on, "off": off}
        if run == ADAPTER:
            # For the post-norm adapter, h and the LM head are frozen vanilla.
            losses["vanilla"] = torch.cat([
                ntp(linear(z.contiguous(), head), target.contiguous(), None)[0]
                for z, target in zip(h.split(C, dim=1), y.split(C, dim=1))], dim=1)
        start = HALF if paired else 0
        losses = {k: v[:, start:] for k, v in losses.items()}
        if paired:
            reset = reset_suffix(model, h, x, y, head)
            assert torch.equal(reset[:, :C], off[:, HALF:HALF+C])
            losses["reset"] = reset
        mask = y[:, start:] != 32759 if group != "dev" else torch.ones_like(y, dtype=torch.bool)
        count = mask.sum(1)
        agg = {k: ((v.double() * mask).sum(1) / count).tolist() for k, v in losses.items()}
        agg["targets"] = count.tolist()
        if paired:
            agg["first_chunk_carry"] = (off[:, HALF:HALF+C].double() -
                                        on[:, HALF:HALF+C]).mean(1).tolist()
        assert all(np.isfinite(v).all() for v in agg.values())
        for j in range(len(tokens)):
            row = {k: v[j] for k, v in agg.items()}
            row["write_gain"] = row["off"] - row["on"]
            if paired:
                row["carry_gain"] = row["reset"] - row["on"]
            means.append(row)
    summary = dict(rows=len(rows), targets=sum(r["targets"] for r in means))
    for key in means[0]:
        if key != "targets":
            summary[key] = estimate([r[key] for r in means])
    if group == "dev":
        assert abs(summary["on"]["mean"] - DEV[run]) < 0.0005, summary
        if run == ADAPTER:
            assert abs(summary["vanilla"]["mean"] - 3.29265302) < 0.0005
    json_write(OUT / f"{run}-{group}.json", means)
    print(run, group, json.dumps(summary))
    return summary


def main():
    configure_attention("fa2")
    torch.backends.cuda.matmul.allow_tf32 = False
    seed_all(42)
    data = PackedData(ROOT / "data")
    result = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  dataset=data.manifest["dataset_revision"], runs={})
    samples_by_group = None
    for run in (JOINT, ADAPTER):
        model = load(run)
        groups = result["runs"][run] = {}
        groups["dev"] = evaluate(model, "dev", np.array(data.arrays["dev"], dtype=np.int64), run)
        if samples_by_group is None:
            samples_by_group = samples(data)
        for key, rows in samples_by_group.items():
            groups[key] = evaluate(model, key, rows, run)
            json_write(OUT / "summary.json", result)
        del model
    print("DOMAIN_EVAL_COMPLETE")


if __name__ == "__main__":
    main()
