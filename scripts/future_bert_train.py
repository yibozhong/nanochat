"""Single-Hopper future-block BERT trainer, using the frozen vanilla packed cache."""
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch

from nanochat.connection_model import schedule
from nanochat.experiment_logging import training_run
from nanochat.future_bert import FutureBert
from nanochat.future_bert_data import batch, grouped_ce, shuffled_prefix_rows
from nanochat.future_bert_protocol import (
    FutureBertConfig, HISTORY, HORIZON, WINDOW, WINDOWS_PER_ROW, ROWS_PER_STEP, EXAMPLES_PER_STEP,
    CORPUS_PER_STEP, TARGETS_PER_STEP, STEPS, counts,
)
from nanochat.packed_training import PackedData, atomic_save, json_write, restore_rng, seed_all, snapshot


def optimizer_for(model):
    peak = 3e-4
    groups = [dict(params=[p for p in model.parameters() if p.ndim == ndim], kind='adamw',
                   initial_lr=peak, weight_decay=wd) for ndim, wd in ((2, .01), (1, 0.))]
    return torch.optim.AdamW(groups, lr=peak, betas=(.9, .98), eps=1e-8, fused=True)


def train_step(model, opt, history, labels, step):
    mult = schedule(opt, step, STEPS, .01)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = model.target_losses(history, labels)
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    opt.step()
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f'Nonfinite CE at step {step+1}')
    return value, grad.item(), mult


@torch.no_grad()
def validate(model, data, prefix_rows=None):
    model.eval()
    nrows = len(data.arrays['dev'])
    sums = torch.zeros(HORIZON, device='cuda', dtype=torch.float64)
    try:
        for start in range(0, nrows, ROWS_PER_STEP):
            num = min(ROWS_PER_STEP, nrows-start)
            h, y = batch(data, 'dev', start, num, 'cuda', prefix_rows)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                losses = model.target_losses(h, y, reduction='none')
            assert losses.shape == y.shape
            sums += losses.sum(dim=0, dtype=torch.float64)
        metrics = grouped_ce(sums, nrows*WINDOWS_PER_ROW)
        if not all(math.isfinite(v) for v in metrics.values()):
            raise FloatingPointError('Nonfinite validation CE')
        return metrics
    finally:
        model.train()


def save_encoder(path, model, source, step, metrics):
    atomic_save(dict(format='nanochat-future-bert-v1', model_config=asdict(model.config),
                     model=model.state_dict(), source=source, step=step, counts=counts(step),
                     dev=metrics), path)


def restore(path, model, opt, source, data_manifest):
    state = torch.load(path, map_location='cpu', weights_only=False)
    step = state['step']
    assert state['source']==source and state['data_manifest']==data_manifest and state['model_config']==asdict(model.config)
    assert state['counts']==counts(step) and 0 <= step <= STEPS
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    restore_rng(state['rng'])
    return step, state['best_dev_ce'], state['training_seconds']


def execute(run_id, recipe):
    root = Path('..')
    source = json.loads((root/'source.json').read_text())
    assert recipe == source['recipe'] == 'future_bert' and source['run_id'] == run_id
    assert source['seed'] == 42 and source['steps'] == (STEPS if source['formal_training'] else 0)
    assert source['batch_tokens']==CORPUS_PER_STEP and source['target_tokens_per_step']==TARGETS_PER_STEP
    assert source['model_config']==asdict(FutureBertConfig())
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.set_num_threads(2)
    data = PackedData(root/'data')
    manifest = data.manifest
    assert manifest['sequence_length']==2048 and manifest['dataset_revision']==source['dataset_revision']
    assert manifest['tokenizer']==source['tokenizer'] and manifest['tokenizer']['vocab_size']==FutureBertConfig().vocab_size
    assert manifest['heldout_shard']=='013' and manifest['train_shards']=='000..012'
    assert len(data.arrays['train']) >= STEPS*ROWS_PER_STEP and len(data.arrays['dev'])==64
    for split, info in manifest['files'].items():
        assert (data.root/(split+'.bin')).stat().st_size==info['rows']*2049*2

    out, ckpt = root/'results'/'train', root/'checkpoints'
    out.mkdir(parents=True, exist_ok=True)
    ckpt.mkdir(exist_ok=True)
    marker = root/'results'/'bert-preflight.json'
    if not marker.exists():
        # Separate process and scratch checkpoint for smoke; formal model and RNG are re-created below.
        print('RESIDUAL_PHASE preflight',run_id,recipe,flush=True)
        subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_future_bert.py'], check=True, timeout=900)
        json_write(marker, dict(source=source, passed=True, gpu=torch.cuda.get_device_name()))
    assert json.loads(marker.read_text())['source']==source
    if not source['formal_training']:
        return 0
    if (out/'summary.json').exists():
        end = json.loads((out/'summary.json').read_text())
        assert end['complete'] and end['run_id']==run_id and end['step']==STEPS
        assert all((ckpt/n).stat().st_size==nbytes for n,nbytes in end['checkpoint_bytes'].items())
        return 0

    seed_all(source['seed'])
    model = FutureBert().to('cuda')
    opt = optimizer_for(model)
    dev_examples = len(data.arrays['dev'])*WINDOWS_PER_ROW
    protocol = dict(steps=STEPS, seed=source['seed'], batch_tokens=CORPUS_PER_STEP,
                    target_tokens_per_step=TARGETS_PER_STEP, examples_per_step=EXAMPLES_PER_STEP,
                    dev_examples=dev_examples, dev_target_tokens=dev_examples*HORIZON,
                    optimizer='AdamW', peak_lr=3e-4, betas=[.9,.98], weight_decay=.01,
                    clip_grad_norm=1., warmup_steps=40, cooldown_fraction=.65,
                    training_dtype='BF16 autocast, FP32 parameters', data_order='packed row order, five disjoint 384-ID windows per row',
                    shuffle='fixed derangement of dev packed rows, same window index, seed 42')
    comparison = dict(version='future-bert-256x128-v1', architecture='bidirectional encoder', depth=6, width=256,
                      context=WINDOW, seed=42, dataset=manifest['dataset_revision'], task='parallel-mask-future-ce')
    config = dict(source=source, model=asdict(model.config), protocol=protocol, data_manifest=manifest,
                  comparison_protocol=comparison, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, parameters=sum(p.numel() for p in model.parameters()),
                  backbone_parameters=sum(p.numel() for p in model.layers.parameters())+model.norm.weight.numel(),
                  logging_backend='wandb', code_commit=source['commit'])
    json_write(out/'config.json',config)
    latest, best_path = ckpt/'latest.pt', ckpt/'best.pt'
    step, best, training_seconds = 0, math.inf, 0.
    if latest.exists():
        step, best, training_seconds = restore(latest, model, opt, source, manifest)
        assert best_path.is_file()
    run = training_run(formal_training=True, manifest_project=source['wandb_project'], config=config,
                       id=run_id, name=source['run_name'], group=source['group'], resume='allow',
                       job_type='pretraining')
    run.define_metric('tokens')
    run.define_metric('train/*',step_metric='tokens')
    run.define_metric('dev/*',step_metric='tokens')
    run.define_metric('shuffled_dev/*',step_metric='tokens')
    def log(metrics):
        run.log(dict(step=step, **counts(step), **metrics))
    def save_latest():
        atomic_save(snapshot(model,opt,step, source=source, model_config=asdict(model.config),counts=counts(step),
                             data_manifest=manifest,best_dev_ce=best,training_seconds=training_seconds),latest)
        json_write(out/'progress.json',dict(run_id=run_id,step=step,**counts(step),best_dev_ce=best))
    def log_dev(metrics):
        log({'dev/'+k:v for k,v in metrics.items()})
        with (out/'validation.jsonl').open('a') as file:
            file.write(json.dumps(dict(step=step,**counts(step),**metrics))+'\n')
        print('BERT_DEV',json.dumps(dict(step=step,**metrics)),flush=True)
    print('FORMAL_TRAINING_BEGIN',source['group'],run_id,flush=True)
    segment_start=time.monotonic()
    try:
        if step==0:
            dev=validate(model,data)
            best=dev['ce']
            save_encoder(best_path,model,source,step,dev)
            save_latest()
            log_dev(dev)
        else:
            print('BERT_RESUME',step,'next packed row',step*ROWS_PER_STEP,flush=True)
        with (out/'steps.jsonl').open('a',buffering=1) as file:
            while step<STEPS:
                start=time.perf_counter()
                h,y=batch(data,'train',step*ROWS_PER_STEP,ROWS_PER_STEP,'cuda')
                loss,grad,mult=train_step(model,opt,h,y,step)
                torch.cuda.synchronize()
                seconds=time.perf_counter()-start
                training_seconds+=seconds
                step+=1
                if step<=5 or step%50==0 or step==STEPS:
                    row=dict(step=step, **counts(step), loss=loss, seconds=seconds, lr_multiplier=mult)
                    file.write(json.dumps(row)+'\n')
                    print(json.dumps(row),flush=True)
                    log({'train/ce':loss,'train/grad_norm':grad,'train/lr':3e-4*mult,
                         'perf/training_seconds':training_seconds, 'perf/corpus_tokens_per_second':CORPUS_PER_STEP/seconds})
                if step==50 or step%250==0 or step==STEPS:
                    dev=validate(model,data)
                    if dev['ce']<best:
                        best=dev['ce'];save_encoder(best_path,model,source,step,dev)
                    log_dev(dev)
                checkpoint_due=time.monotonic()-segment_start >= source['checkpoint_seconds']
                if step%500==0 or step==STEPS or checkpoint_due:
                    save_latest()
                if step<STEPS and checkpoint_due:
                    run.finish()
                    return 85
        # Re-evaluate from a recovered endpoint as well (latest may have been saved before export).
        dev=validate(model,data)
        shuffled=validate(model,data,shuffled_prefix_rows(len(data.arrays['dev']),source['seed']))
        delta={k:shuffled[k]-dev[k] for k in dev}
        save_encoder(ckpt/'final.pt',model,source,step,dev)
        log({**{'shuffled_dev/'+k:v for k,v in shuffled.items()},
             **{'shuffled_dev/delta_'+k:v for k,v in delta.items()}})
        result=dict(complete=True,run_id=run_id,step=step,**counts(step),training_tokens=step*CORPUS_PER_STEP,
                    final_dev_ce=dev['ce'], best_dev_ce=best,training_seconds=training_seconds, gpu=config['gpu'],
                    dev=dev,shuffled_dev=shuffled,shuffled_minus_clean=delta,dev_examples=dev_examples,
                    dev_target_tokens=dev_examples*HORIZON,checkpoint_bytes={n:(ckpt/n).stat().st_size for n in ('latest.pt','best.pt','final.pt')})
        run.summary.update(result)
        run.finish()
        json_write(out/'summary.json',result)
        print('BERT_COMPLETE',json.dumps(result),flush=True)
        return 0
    except Exception:
        run.finish(exit_code=1)
        raise
