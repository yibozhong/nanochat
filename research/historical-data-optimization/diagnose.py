"""Paired, local diagnostics on the 40-step smoke checkpoint. No formal weights or logging."""
import copy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nanochat.connection_experiment import configure_attention
from nanochat.connection_model import ConnectionConfig, ConnectionModel, optimizer_for, schedule
from nanochat.historical_data import HistoricalDataOptimization, PROBE_RADIUS
from nanochat.packed_training import PackedData, evaluate, json_write, seed_all, train_step


def tensor_dot(left, right):
    return torch.stack([(a.float() * b.float()).sum() for a, b in zip(left, right, strict=True)]).sum()


def alignment(grads, history):
    dot = tensor_dot(grads, history)
    norm = tensor_dot(grads, grads).sqrt()
    ref_norm = tensor_dot(history, history).sqrt()
    return dict(dot=dot.item(), grad_norm=norm.item(), cosine=(dot / (norm * ref_norm)).item())


def fresh(config):
    seed_all(42)
    model = ConnectionModel(config).prepare(compile_blocks=True)
    opt, decay = optimizer_for(model)
    return model, opt, decay


def dose_replay(config, data, horizon, strength):
    model, opt, decay = fresh(config)
    hist = HistoricalDataOptimization(strength)
    initial = evaluate(model, data)[0]
    for step in range(40):
        schedule(opt, step, horizon, decay)
        train_step(model, opt, data, step, historical=hist)
    return dict(steps=40, initial_dev_ce=initial, clean_dev_ce=evaluate(model, data)[0])


def inspect_update(model, opt, trial, trial_opt, hist, data, step, horizon, decay):
    ids, targets = data.batch('train', step*16, 16)
    nx, ny = data.batch('train', (step+1)*16, 16)
    px, py = data.batch('train', (step-1)*16, 16)
    emb = model.wte(ids).detach()
    probes = hist.probes(model)
    delta = hist.perturbation(model, ids, targets, emb, probes)
    half_radius = hist.perturbation(model, ids, targets, emb, hist.probes(model, radius=PROBE_RADIUS/2))
    wrong_labels = hist.perturbation(model, ids, targets.roll(1, 0), emb, probes)
    token_ratio = delta.norm(dim=-1) / emb.float().norm(dim=-1)
    names, params = zip(*model.named_parameters())
    previous = [hist.previous[n] for n in names]
    schedule(opt, step, horizon, decay)
    before = evaluate(model, data)[0]
    row = dict(step=step+1, clean_dev_before=before,
               half_radius_cosine=F.cosine_similarity(delta.flatten(1), half_radius.flatten(1)).mean().item(),
               token_relative_norm_q50_q95_q99=torch.quantile(token_ratio, torch.tensor([.5, .95, .99], device='cuda')).tolist(),
               cases={})
    for name, offset in [('clean', None), ('1pct', .1*delta), ('5pct', .5*delta),
                         ('10pct', delta), ('10pct_shuffled_probe_targets', wrong_labels)]:
        # Fresh copies of the SAME optimizer buffers, weights and scheduled LR
        # for every candidate. Only the probe sees shuffled labels in the control.
        trial.load_state_dict(model.state_dict())
        trial_opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        trial_opt.zero_grad(set_to_none=True)
        if offset is None:
            loss = trial(ids, targets)
        else:
            x = trial.wte(ids)
            loss = trial(ids, targets, input_embeddings=(x + offset).to(x.dtype))
        loss.backward()
        grads = [p.grad for p in trial.parameters()]
        case = alignment(grads, previous)
        case['training_ce'] = loss.item()
        groups = {'input_table': [], 'head': [], 'blocks': []}
        for i, n in enumerate(names):
            group = 'input_table' if n == 'wte.weight' else 'head' if n == 'lm_head.weight' else 'blocks'
            groups[group].append(i)
        case['group_dots'] = {group: tensor_dot([grads[i] for i in ix], [previous[i] for i in ix]).item()
                              for group, ix in groups.items()}
        trial_opt.step()
        update = [(p.detach().float() - old.detach().float()) for p, old in zip(trial.parameters(), params, strict=True)]
        if name == 'clean':
            clean_update = update
        update_norm = tensor_dot(update, update).sqrt()
        case['update_norm'] = update_norm.item()
        case['predicted_previous_loss_decrease'] = -tensor_dot(update, previous).item()
        case['update_cosine_to_clean'] = (tensor_dot(clean_update, update)
            / (tensor_dot(clean_update, clean_update).sqrt() * update_norm)).item()
        case['clean_dev_after'] = evaluate(trial, data)[0]
        with torch.no_grad():
            case['next_clean_batch_ce'] = trial(nx, ny).item()
            case['previous_clean_batch_ce'] = trial(px, py).item()
        row['cases'][name] = case
    actual = train_step(model, opt, data, step, historical=hist)
    assert abs(actual - row['cases']['10pct']['training_ce']) < 1e-4
    return row


def main(checkpoint, baseline_summary, hdo_summary, output):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    configure_attention('fa2')
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)
    assert state['step'] == 40 and state['protocol']['historical_data']['strength'] == .1
    config = ConnectionConfig.from_checkpoint(state['config'])
    horizon = state['protocol']['schedule_steps']
    data = PackedData('../data')
    model, opt, decay = fresh(config)
    model.load_state_dict(state['model'])
    opt.load_state_dict(state['optimizer'])
    hist = HistoricalDataOptimization(.1)
    hist.restore(model, state['historical_gradient'], state['step'])
    del state
    trial, trial_opt, _ = fresh(config)
    result = dict(gpu=torch.cuda.get_device_name(), seed=42, producer='local_diagnostic',
                  formal_checkpoint_used=False, rows=[], doses={})
    for step in range(40, 48):
        row = inspect_update(model, opt, trial, trial_opt, hist, data, step, horizon, decay)
        result['rows'].append(row)
        json_write(output, result)
        print('HDO_COUNTERFACTUAL', row['step'], row['cases']['clean']['dot'], row['cases']['10pct']['dot'],
              row['cases']['10pct']['clean_dev_after'] - row['cases']['clean']['clean_dev_after'], flush=True)
    del model, opt, trial, trial_opt, hist
    for label, summary_path in [('0pct', baseline_summary), ('10pct', hdo_summary)]:
        summary = json.loads(Path(summary_path).read_text())
        result['doses'][label] = dict(steps=summary['steps'], initial_dev_ce=summary['initial_dev_ce'],
                                      clean_dev_ce=summary['final_dev_ce'])
    for label, strength in [('1pct', .01), ('5pct', .05)]:
        result['doses'][label] = dose_replay(config, data, horizon, strength)
    json_write(output, result)
    print('HDO_40_STEP_DOSES', json.dumps(result['doses']), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
