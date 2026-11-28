"""Leave out one complete trained block at a time on the packed validation split."""
import csv
import gc
import json
import math
from pathlib import Path
import shutil
import tarfile
import time

import numpy as np
import torch

from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, build_connection_model
from nanochat.packed_training import PackedData, evaluate, json_write, seed_all
from scripts.connection_depth_diagnostic import summarized


@torch.no_grad()
def sequence_losses(model, batches):
    rows = []
    for x, y in batches:
        loss = model(x, y, loss_reduction='none')
        assert loss.shape == y.shape
        rows.append(loss.double().mean(dim=1))
    values = torch.cat(rows).cpu().numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError('Nonfinite validation CE')
    return values


def evaluate_one(root, label, spec, data, batches):
    checkpoint = root / f'{label}-latest.pt'
    with tarfile.open(root/spec['archive'], 'r:') as bundle:
        member = bundle.getmember('checkpoints/latest.pt')
        assert member.isfile() and member.size == spec['checkpoint_bytes']
        with bundle.extractfile(member) as src, checkpoint.open('wb') as dest:
            shutil.copyfileobj(src, dest)
    state = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=False)
    assert (state['run_id'], state['step'], state['source']['commit']) == (spec['run_id'], 30518, spec['train_commit'])
    assert state['protocol']['microbatch'] == len(batches[0][0]) == 8
    assert state['data_manifest']['files']['dev'] == data.manifest['files']['dev']
    assert all(state['data_manifest'][k] == data.manifest[k] for k in ('dataset_revision', 'tokenizer', 'sequence_length'))
    cfg = ConnectionConfig.from_checkpoint(state['config'])
    assert (cfg.architecture, cfg.variant, cfg.depth, cfg.width, cfg.heads, cfg.sequence_length) == ('vanilla', 'baseline', 128, 256, 2, 2048)
    chord = label == 'static'
    if chord:
        assert (cfg.residual_mode, cfg.chord_six_controls, cfg.velocity_init, cfg.chord_velocity_geometry,
                cfg.chord_state_dtype) == ('ngpt_lookahead', 'static', 'token', 'project_only', 'bfloat16')
    else:
        assert label == 'vanilla' and cfg.residual_mode == 'vanilla'
    model = build_connection_model(cfg).prepare(compile_blocks=True).eval()
    model.load_state_dict(state['model'], strict=True)
    del state
    checkpoint.unlink()
    assert len(model.compiled_steps) == cfg.depth
    reference, tokens = evaluate(model, data, microbatch=8)
    assert tokens == 131072 and math.isclose(reference, spec['logged_dev_ce'], abs_tol=.001), (reference, spec)
    baseline = sequence_losses(model, batches)
    assert math.isclose(baseline.mean(), reference, abs_tol=2e-5)
    print('BLOCK_SKIP_REFERENCE', label, tokens, reference, spec['logged_dev_ce'], flush=True)

    calls = 0

    def skip_position(h, cos, sin, kv_cache):
        nonlocal calls
        calls += 1
        return h

    def skip_position_and_velocity(h, v, cos, sin, kv_cache):
        nonlocal calls
        calls += 1
        return h, v

    deltas = []
    rows = []
    for index, original in enumerate(model.compiled_steps):
        start = time.perf_counter()
        calls = 0
        model.compiled_steps[index] = skip_position_and_velocity if chord else skip_position
        try:
            skipped = sequence_losses(model, batches)
        finally:
            model.compiled_steps[index] = original
        assert calls == len(batches)
        delta = skipped - baseline
        stats = summarized(delta)
        deltas.append(delta)
        rows.append(dict(model=label, run_id=spec['run_id'], block=index+1, baseline_ce=reference,
                         skipped_ce=float(skipped.mean()), delta_ce=stats['mean'],
                         ci95_low=stats['ci95'][0], ci95_high=stats['ci95'][1]))
        if (index+1) % 16 == 0:
            print('BLOCK_SKIP_PROGRESS', label, index+1, cfg.depth, 'last_seconds', round(time.perf_counter()-start, 2), flush=True)
    restored, count = evaluate(model, data, microbatch=8)
    assert count == tokens and math.isclose(restored, reference, abs_tol=1e-6)
    del model
    per_sequence = np.stack(deltas)  # block × validation sequence
    out = root/'results'
    np.savez(out/f'{label}-sequence-ce.npz', baseline=baseline, delta_ce=per_sequence)
    return rows, per_sequence, dict(run_id=spec['run_id'], step=30518, logged_dev_ce=spec['logged_dev_ce'],
                                    baseline_ce=reference, restored_ce=restored, tokens=tokens)


def main():
    root = Path('..').resolve()
    source = json.loads((root/'source.json').read_text())
    data = PackedData(root/'data')
    assert len(data.arrays['dev']) == 64 and data.manifest['sequence_length'] == 2048
    assert torch.cuda.device_count() == 1
    configure_attention('fa2')
    seed_all(42)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    batches = [data.batch('dev', i, 8) for i in range(0, 64, 8)]
    rows = []
    measurements, models = {}, {}
    for label in ('vanilla', 'static'):
        result, measurements[label], models[label] = evaluate_one(root, label, source['models'][label], data, batches)
        rows.extend(result)
        gc.collect()
        torch.cuda.empty_cache()
    out = root/'results'
    with (out/'block-skip.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    quarters = {}
    for lo in range(0, 128, 32):
        by_seq = {k: v[lo:lo+32].mean(axis=0) for k,v in measurements.items()}
        by_seq['static_minus_vanilla'] = by_seq['static'] - by_seq['vanilla']
        quarters[f'{lo+1}-{lo+32}'] = {k: summarized(v) for k,v in by_seq.items()}
    report = dict(complete=True, formal_training=False, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                  models=models, quarters=quarters, intervention='Skip one full block per forward; carry h and, for Chord, v unchanged.',
                  intervals='Paired bootstrap over 64 packed sequences; quarters average independent single-block skips.')
    json_write(out/'block-skip.json', report)
    print('BLOCK_SKIP_FINISHED', json.dumps(quarters), flush=True)


if __name__ == '__main__':
    main()
