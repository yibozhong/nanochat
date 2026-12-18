"""Validate each pinned configuration before sequential training on a single GPU."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .submit import POST_FW_SPECS, ABLATION_ARGS, BATCH_TOKENS, CHORD_ARGS, CHORD_EXPIRY_RECIPES, MAX_PAIRED_STEP_TIME_RATIO, VANILLA_TRIALS, RECIPES, STEPS, SUITE, SUITES, TOKEN_COMPONENTS, chord_args, make_source, save
from nanochat.experiment_logging import PROJECT, passes_quarter_gate
from .submit import ADAPTER_ARCHIVE, ADAPTER_BASE, ADAPTER_MODES

ROOT = Path('..')
RESULTS = Path('results')
FA3_REVISION = 'de87b9b5af06dd9984df595bef90b2eba44b181a'


def read(path):
    return json.loads(path.read_text())


def manifest_runs(manifest, run_id, recipe):
    assert (manifest['run_id'], manifest['recipe']) == (run_id, recipe)
    runs = manifest['runs'] if recipe in SUITES else [manifest]
    if recipe in SUITES:
        assert tuple(s['recipe'] for s in runs) == SUITES[recipe]
        assert len({s['run_id'] for s in runs}) == len(runs) and runs[0]['run_id'] == run_id
        for index, s in enumerate(runs):
            if recipe == SUITE:
                assert s['baseline_run'] == ('self' if index < 2 else run_id)
            else:
                assert s['baseline_run'] == (manifest['baseline_run'] if index == 0 else run_id)
                assert s['velocity_init'] == 'zero'
            assert s['group'] == manifest['group']
    for s in runs:
        assert s['recipe'] in (*RECIPES, *ABLATION_ARGS)
        assert s['schedule_steps'] == STEPS and s['steps'] in (0, STEPS)
        assert s['seed'] == 42 and s['formal_training'] == bool(s['steps'])
        adapter = s['recipe'] in ADAPTER_MODES
        mode = ADAPTER_MODES.get(s['recipe'], 'online')
        if adapter:
            assert s['initialization'] == 'fresh_adapter_on_frozen_vanilla' and s['trainable'] == 'fw_only'
            assert s['post_fw_position'] == 'after_final_norm_before_frozen_head'
            assert s['adapter_base'] == s['baseline_run'] == ADAPTER_BASE and s['adapter_base_step'] == STEPS
            assert s['adapter_archive'] == ADAPTER_ARCHIVE and s['adapter_member'] == f'checkpoints/{ADAPTER_BASE}/latest.pt'
            assert s['replay_training_rows'] == s['steps'] * BATCH_TOKENS // 2048 and 'baseline_curve' not in s
        else:
            assert s['initialization'] == 'fresh'
        if s['wandb_project'] != PROJECT:
            latest = ROOT/'checkpoints'/(s['run_id'] if recipe in SUITES else '')/'latest.pt'
            if s['wandb_project'] != 'nanochat' or not latest.is_file():
                raise ValueError(f'New formal runs use {PROJECT}')
        assert s['matched_backbone_init'] == (not adapter) and s['residual_projection_init'] == 'zero'
        args = dict(option[2:].split('=', 1) for option in s['model_args'] if '=' in option)
        assert args.get('fw-adapter-base') == ('../fw-base.pt' if adapter else None)
        assert args.get('fw-adapter-mode', 'online') == s.get('fw_adapter_mode', 'online') == mode
        if mode != 'online':
            assert s['adapter_control_run'] == '483a37a4'
            assert s['post_fw_updates_per_sequence'] == (0 if mode == 'static' else 7)
            assert s['post_fw_meta_gradient'] == ('disabled' if mode == 'static' else 'full')
        if mode == 'depth':
            assert s['adapter_input_layers'] == 8 and s['adapter_depth_queries'] == 1
        assert args['residual-projection-init'] == 'zero' and args['variant'] == s['connection_variant']
        assert (args['architecture'], args['attention-backend']) == (s['architecture'], s['attention_backend'])
        if s['recipe'] == 'vanilla_endpoint_flow':
            assert s['model_variant'] == 'endpoint_flow' and s['baseline_run'] == 'a2793a7e'
            assert (args['architecture'], args['variant'], args['attention-backend']) == ('vanilla', 'baseline', 'fa2')
            assert not s['vanilla_value_embeddings'] and 'ce_gate' not in s
            assert s['endpoint'] == dict(alpha_init=1., k_init=1., k_transform='softplus',
                                         state_dtype='bfloat16', initial_endpoint='normalized_input')
        if s['recipe'] in ('swa_depth_fw_qo', *POST_FW_SPECS):
            full = s['recipe'] in POST_FW_SPECS and POST_FW_SPECS[s['recipe']][0] == 0
            assert s['attention_backend'] == ('fa2' if full else 'fa3')
            assert s['window_pattern'] == args['window-pattern'] == ('L' if full else 'S')
            assert int(args['attention-window']) == s['attention_window'] == (0 if full else 256)
            assert s['sequence_length'] == 2048 and s['microbatch'] == 16
            if s['recipe'] in POST_FW_SPECS:
                assert '--post-fw' in s['model_args'] and '--depth-fw' not in s['model_args']
                _, chunk, scale, (online, aux), qo_init, inner = POST_FW_SPECS[s['recipe']]
                assert s['post_fw_reference'] == 'b9903f95'
                assert int(args.get('fw-chunk', 256)) == s['post_fw_chunk'] == chunk
                assert float(args.get('post-fw-write-scale', 1.)) == s.get('post_fw_write_scale', 1.) == scale
                assert args.get('post-fw-inner-optimizer', 'muon') == s.get('post_fw_inner_optimizer', 'muon') == inner
                assert s['post_fw_muon_steps'] == (0 if inner == 'sgd' or mode == 'static' else 5)
                if inner == 'sgd':
                    assert s['post_fw_sgd_base_lr'] == s['post_fw_inner_lr'] * scale
                assert float(args.get('post-fw-aux-weight', 0.)) == s.get('post_fw_aux_weight', 0.) == aux
                assert float(args.get('post-fw-online-weight', 1.-aux)) == s.get('post_fw_online_weight', 1.-aux) == online
                assert ('--post-fw-no-qo' in s['model_args']) == (qo_init is None)
                assert ('--post-fw-identity-qo' in s['model_args']) == (qo_init == 'identity')
                assert s['post_fw_qo_init'] == qo_init and s['post_fw_qo'] == ('private' if qo_init else 'none')
                if qo_init in (None, 'identity'):
                    assert s['post_fw_read_gate_init'] == 'zero' and s['baseline_run'] == 'a2793a7e'
                assert s['post_fw_loss'] == 'softcapped_ntp' and s['post_fw_softcap'] == 15.
                assert s['post_fw_final_norm'] == 'vanilla_rmsnorm'
            else:
                assert '--depth-fw-qo' in s['model_args'] and s['baseline_run'] == '12b7d6bd'
        if s['recipe'] in ABLATION_ARGS or s['recipe'] in TOKEN_COMPONENTS:
            assert s['model_args'] == chord_args(s['recipe'])
        if s['recipe'] in CHORD_EXPIRY_RECIPES:
            assert bool(s.get('chord_expiry_bypass')) == (s['recipe'] == 'chord_expiry_bypass')
            if s.get('chord_expiry_bypass'):
                # Recovery uses the timing limit saved with each run.
                assert s['max_paired_step_time_ratio'] in (1.15, MAX_PAIRED_STEP_TIME_RATIO)
                assert s.get('speed_gate_mode', 'enforce') in ('enforce', 'report_only')
                assert s['persistent_write'] == 'full_force' and s['read_gain_init'] == 0.
            assert s['chord_expiry'] and s['model_args'] == chord_args('chord_next_bf16') + ['--' + s['recipe'].replace('_', '-')]
            assert (s['baseline_run'], s['gate_baseline_run']) == ('7337b20d', 'a2793a7e')
        if s['recipe'] in CHORD_ARGS:
            geometry = args['chord-velocity-geometry']
            assert geometry == s.get('chord_velocity_geometry', geometry)
            assert s['model_args'] == chord_args(s['recipe'], s['velocity_init'], geometry, s.get('chord_zero_mu', False))
            assert args['chord-six-controls'] == s['chord_controls'] and '--chord-update-based' in s['model_args']
            assert args['chord-soft-force-tau'] == '0.05' and args['chord-state-dtype'] == 'bfloat16'
    return runs


def environment(s):
    env = os.environ.copy()
    if s['attention_backend'] == 'fa3':
        env.pop('NANOCHAT_DISABLE_FA3', None)
        env.update(HF_HOME=str((ROOT/'fa3-cache').resolve()), NANOCHAT_FA3_REVISION=FA3_REVISION, HF_HUB_OFFLINE='0')
    else:
        env['NANOCHAT_DISABLE_FA3'] = '1'
    return env


def train_args(s, *, smoke=False):
    if any(s.get(k) for k in ('historical_strength','lookahead_strength','procedural')) or s.get('future_latent_lambda') is not None:
        raise ValueError('Replay retired training objectives with their pinned source commit')
    flags = []
    if s.get('channel_normalized_attention'):
        flags += ['--attention-kernel', 'channel_normalized']
    if s['recipe'] in VANILLA_TRIALS:
        flags.append('--' + VANILLA_TRIALS[s['recipe']].replace('_', '-'))
    if s.get('vanilla_value_embeddings'):
        flags.append('--vanilla-value-embeddings')
    if 'model_shape' in s:
        for key, value in s['model_shape'].items():
            flags.extend(['--'+key, str(value)])
        flags.extend(['--residual-grad-every', str(s['residual_grad_every'])])
    if s['matched_backbone_init']:
        flags.append('--matched-backbone-init')
    return [sys.executable, '-m', 'scripts.connection_train', *flags, *s['model_args'],
            '--schedule-steps', str(s['schedule_steps']), '--seed', str(s['seed']),
            '--microbatch', str(s['microbatch']), '--data-dir', '../data']


def expiry_control(s, recipe):
    data = dict(data_uri=s['data_uri'], manifest=dict(dataset_revision=s['dataset_revision'], tokenizer=s['tokenizer']))
    return make_source(recipe, s['plan'], 0, s['group'], recipe, 'self', s['commit'], data)


def preflight(s, directory):
    marker = directory/'preflight.json'
    if marker.exists():
        report = read(marker)
        assert report['source'] == s
        return report
    print('RESIDUAL_PHASE preflight', s['run_id'], s['recipe'], flush=True)
    save(Path('source.json'), s)
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(environment(s), WANDB_MODE='disabled')
    channel_normalized = bool(s.get('channel_normalized_attention'))
    chord_expiry = s['recipe'] in CHORD_EXPIRY_RECIPES
    bypass = s['recipe'] == 'chord_expiry_bypass'
    if s['recipe'] in ('swa_depth_fw_qo', *POST_FW_SPECS):
        # CPU float64 reference tests must not dispatch to the GPU-only FA3 kernel.
        tests = ['tests/test_depth_fw.py', 'tests/test_depth_fw_swa.py']
        post = s['recipe'] in POST_FW_SPECS
        if post:
            tests.append('tests/test_serial_fw.py')
        subprocess.run([sys.executable, '-m', 'pytest', '-q', *tests],
                       env=dict(env, NANOCHAT_DISABLE_FA3='1'), check=True, timeout=900)
        output = 'swa-comparison.json' if s['attention_window'] else 'full-comparison.json'
        subprocess.run([sys.executable, '-m', 'scripts.depth_fw_check',
                        '--compare-post' if post else '--compare-swa', str(s['attention_window']),
                        *[arg for arg in s['model_args'] if arg in ('--post-fw-no-qo', '--post-fw-identity-qo')],
                        *[arg for arg in s['model_args'] if arg.startswith(('--fw-chunk=', '--fw-adapter-base=', '--fw-adapter-mode=',
                                                                          '--post-fw-write-scale=',
                                                                          '--post-fw-inner-optimizer=',
                                                                          '--post-fw-online-weight=', '--post-fw-aux-weight='))],
                        '--microbatch', str(s['microbatch']),
                        '--out', str(directory/output)], env=env, check=True, timeout=1800)
    if chord_expiry or s['recipe'] in ('depth_fw', 'depth_fw_qo'):
        test = s['recipe'] if chord_expiry else 'depth_fw'
        subprocess.run([sys.executable, '-m', 'pytest', '-q', f'tests/test_{test}.py'],
                       env=env, check=True, timeout=900)
    if s['recipe'] == 'serial_fw':
        subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_depth_fw.py', 'tests/test_serial_fw.py'],
                       env=env, check=True, timeout=900)
        subprocess.run([sys.executable, '-m', 'scripts.depth_fw_check', '--compare-serial',
                        '--microbatch', str(s['microbatch']), '--out', str(directory/'serial-comparison.json')],
                       env=env, check=True, timeout=1800)
    if s['recipe'] == 'depth_fw_qo':
        subprocess.run([sys.executable, '-m', 'scripts.depth_fw_check', '--compare-qo',
                        '--microbatch', str(s['microbatch']), '--out', str(directory/'qo-comparison.json')],
                       env=env, check=True, timeout=1800)
    vanilla_trial = VANILLA_TRIALS.get(s['recipe'])
    if vanilla_trial:
        subprocess.run([sys.executable, '-m', 'pytest', '-q', f'tests/test_{vanilla_trial}.py'],
                       env=env, check=True, timeout=900)
    if channel_normalized:
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '-s', 'tests/test_channel_normalized_attention.py'],
                       env=env, check=True, timeout=1200)
        subprocess.run([sys.executable, '-m', 'research.connections.channel_attention_bench',
                        '--output', str(directory/'kernel-benchmark.json')], env=env, check=True, timeout=1200)
    if s['recipe'] in ABLATION_ARGS:
        test = s['recipe'].removeprefix('chord_scalar_')
        subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_scalar_components.py::test_' + test],
                       env=env, check=True, timeout=600)
    if s['recipe'] in TOKEN_COMPONENTS:
        subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/test_token_components.py',
                        '-k', s['recipe'].removeprefix('chord_token_')], env=env, check=True, timeout=600)
    if s.get('vanilla_value_embeddings'):
        ve_recipe = 'vanilla_baseline' if vanilla_trial else s['recipe']
        subprocess.run([sys.executable, '-m', 'pytest', '-q',
                        f"tests/test_vanilla_value_embeddings.py::test_value_embedding_path[{ve_recipe}]"],
                       env=env, check=True, timeout=900)
    elif s['recipe'] == 'chord_scalar_bf16':
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '-s', 'tests/test_chord_soft_scalar.py',
                        'tests/test_chord_six_controls.py'],
                       env=env, check=True, timeout=600)
    elif s['recipe'] == 'chord_next_bf16':
        subprocess.run([sys.executable, '-m', 'research.connections.ngpt.next_soft_preflight'],
                       env=env, check=True, timeout=2400)
    # Diagnostic checkpoints and optimizer state live only in scratch.
    with tempfile.TemporaryDirectory(dir=ROOT, prefix='residual-smoke-') as tmp:
        out = Path(tmp)
        paired_run = channel_normalized or bool(vanilla_trial) or chord_expiry
        nsteps = 40 if paired_run else 4
        args = [*train_args(s, smoke=True), '--output-dir', tmp, '--steps', str(nsteps), '--run-id', 'smoke-'+s['run_id']]
        first_stop = 2
        first = subprocess.run([*args, '--check-zero-init-gradients', '--segment-steps', str(first_stop)],
                               env=env, timeout=2400)
        if first.returncode != 85 or read(out/'progress.json')['step'] != first_stop:
            raise RuntimeError(f"{s['recipe']} failed to checkpoint at diagnostic step {first_stop} (exit {first.returncode})")
        subprocess.run([*args, '--resume', 'auto'], env=env, check=True, timeout=2400)
        summary, config = read(out/'summary.json'), read(out/'config.json')
        rows = [json.loads(line) for line in (out/'steps.jsonl').read_text().splitlines()]
        assert [r['step'] for r in rows] == list(range(1, nsteps+1)) and all(math.isfinite(r['loss']) for r in rows)
        assert summary['complete'] and summary['source'] == s and math.isfinite(summary['final_dev_ce'])
        backend = 'channel_normalized_triton' if channel_normalized else s['attention_backend']
        assert config['logging_backend'] == 'local' and config['actual_attention_backend'] == backend
        report = dict(source=s, first_gradients=read(out/'first-gradients.json'), gpu=config['gpu'],
                      step_losses=[r['loss'] for r in rows], resumed_at=2, final_dev_ce=summary['final_dev_ce'])
        if paired_run:
            control = out/'vanilla'
            control_source = dict(s, channel_normalized_attention=False)
            if chord_expiry:
                control_source = expiry_control(s, 'vanilla_baseline')
                save(Path('source.json'), control_source)
            if vanilla_trial:
                control_source.update(recipe='vanilla_baseline', model_variant='baseline', vanilla_value_embeddings=False)
                control_source.pop('ce_gate', None)
                control_source.pop('channel', None)
                control_source.pop('endpoint', None)
                save(Path('source.json'), control_source)
            subprocess.run([*train_args(control_source, smoke=True), '--steps', str(nsteps),
                            '--output-dir', str(control), '--run-id', 'control-'+s['run_id']],
                           env=env, check=True, timeout=2400)
            if vanilla_trial or chord_expiry:
                save(Path('source.json'), s)
            control_rows = [json.loads(line) for line in (control/'steps.jsonl').read_text().splitlines()]
            baseline = read(control/'summary.json')
            # Fused CE reduces each batch in FP32. The final Python mean can
            # preserve sub-ULP differences between two clean GPU evaluations.
            assert len(control_rows) == nsteps and all(math.isfinite(r['loss']) for r in control_rows)
            control_params = read(control/'config.json')['parameters']
            measurements = [('vanilla', control_rows, baseline)]
            if chord_expiry:
                parent = out/'chord'
                parent_source = expiry_control(s, 'chord_next_bf16')
                save(Path('source.json'), parent_source)
                subprocess.run([*train_args(parent_source, smoke=True), '--steps', str(nsteps),
                                '--output-dir', str(parent), '--run-id', 'chord-'+s['run_id']],
                               env=env, check=True, timeout=2400)
                save(Path('source.json'), s)
                parent_rows = [json.loads(line) for line in (parent/'steps.jsonl').read_text().splitlines()]
                parent_stats = read(parent/'summary.json')
                assert len(parent_rows) == nsteps and all(math.isfinite(r['loss']) for r in parent_rows)
                assert math.isfinite(parent_stats['final_dev_ce']) and config['model']['chord_expiry']
                assert config['model']['chord_expiry_bypass'] == bypass
                assert config['parameters'] - read(parent/'config.json')['parameters'] == (30960 if bypass else 32000)
                if bypass:
                    gains = read(out/'expiry-read-gains.json')
                    assert gains['step'] == nsteps and gains['lifetimes'] == [1, 4]
                    assert all(math.isfinite(g) for g in gains['metrics'].values())
                    assert all(gains['metrics'][f'expiry/gain_{k}_rms'] > 0 for k in (1, 4))
                    save(directory/'smoke-read-gains.json', gains)
                    print('BYPASS_SMOKE_READ_GAINS', json.dumps(gains['metrics']), flush=True)
                assert abs(parent_stats['initial_dev_ce'] - summary['initial_dev_ce']) < 2e-6
                measurements.append(('chord', parent_rows, parent_stats))
            elif vanilla_trial:
                shape = config['model']
                d, v = shape['width'], shape['vocab_size']
                groups, sites = 2*shape['heads'], 2*shape['depth']
                if vanilla_trial in ('writer_expiry', 'expiry_horizon_read'):
                    assert shape['vanilla_value_embeddings'] == s['vanilla_value_embeddings']
                    extra = ((shape['depth']+1)//2)*(v*d+12*shape['heads']) if s['vanilla_value_embeddings'] else 0
                    assert shape['writer_expiry']
                    extra += sites*2*(d+groups)
                    if vanilla_trial == 'expiry_horizon_read':
                        assert not shape['vanilla_value_embeddings']
                        extra += (sites-1)*2*d
                elif vanilla_trial == 'endpoint_flow':
                    extra = 2*sites - 1
                    assert config['residual_mixing'] == 'endpoint_flow' and not shape['vanilla_value_embeddings']
                    assert config['compute_estimate']['additional_parameters'] == extra
                    values = read(out/'endpoint-controls.json')
                    assert values['step'] == nsteps
                    assert len(values['alpha']) == len(values['fraction']) == sites and len(values['k']) == sites-1
                    assert all(0 < x <= 1 for x in values['fraction']) and values['fraction'][-1] == 1
                    assert all(k > 0 for k in values['k'])
                    for key in ('alpha', 'k'):
                        assert all(map(math.isfinite, values[key])) and any(abs(x-1.) > 1e-6 for x in values[key])
                    report['endpoint_controls'] = values
                elif vanilla_trial == 'source_channel':
                    extra = 2*d*shape['depth']
                    assert shape['source_channel'] and shape['architecture'] == 'vanilla'
                    assert config['residual_mixing'] == 'source_channel'
                    assert config['attention_rule'] == 'original' and config['ffn_rule'] == 'original'
                    assert not shape['vanilla_value_embeddings'] and shape['variant'] == 'baseline'
                    assert config['compute_estimate']['additional_parameters'] == extra
                    report['channel_checks'] = read(out/'channel-40.json')
                    assert report['channel_checks']['step'] == nsteps
                    assert all(math.isfinite(report['channel_checks'][k]) for k in ('plain', 'flat', 'direct', 'past', 'entropy', 'eight'))
                    assert report['channel_checks']['full'] == summary['final_dev_ce']
                elif vanilla_trial == 'frame_write_expiry':
                    assert shape['frame_transport'] and shape['writer_expiry'] and shape['expiry_horizon_read']
                    assert not shape['vanilla_value_embeddings']
                    extra = 3*sites + sites*2*(d+groups) + (sites-1)*2*d
                else:
                    assert vanilla_trial == 'frame_transport'
                    assert not shape['vanilla_value_embeddings']
                    extra = 3*sites
                assert config['parameters'] == control_params + extra
                variant_flag = 'frame_transport' if vanilla_trial == 'frame_write_expiry' else vanilla_trial
                assert shape[variant_flag] and not read(control/'config.json')['model'][variant_flag]
                assert abs(summary['initial_dev_ce'] - baseline['initial_dev_ce']) < 2e-6
                report.update(parameters=config['parameters'], vanilla_parameters=control_params,
                              initial_clean_dev_ce=[baseline['initial_dev_ce'], summary['initial_dev_ce']])
            elif channel_normalized:
                m = config['model']
                assert config['parameters'] == control_params + m['depth']*m['width']**2
                assert abs(summary['initial_dev_ce'] - baseline['initial_dev_ce']) < 2e-6
                report.update(parameters=config['parameters'], vanilla_parameters=control_params, kernel_benchmark='kernel-benchmark.json')
            paired = {}
            label = 'channel_normalized'
            if vanilla_trial:
                label = vanilla_trial
            if chord_expiry:
                label = s['recipe']
            measurements.append((label, rows, summary))
            for name, steps, stats in measurements:
                timed = steps[10:-1]
                paired[name] = dict(tokens_per_second=len(timed)*BATCH_TOKENS / sum(r['seconds'] for r in timed),
                                    peak_allocated_bytes=stats['peak_allocated_bytes'], clean_dev_ce=stats['final_dev_ce'])
            report.update(paired=paired, timing_steps=[11, nsteps-1], clean_dev_tokens_trained=nsteps*BATCH_TOKENS)
            print(label.upper() + '_PAIRED_PREFLIGHT', json.dumps(paired), flush=True)
            if chord_expiry:
                report['step_time_ratio_vs_chord'] = paired['chord']['tokens_per_second'] / paired[label]['tokens_per_second']
            if vanilla_trial or chord_expiry:
                ratio = paired['vanilla']['tokens_per_second'] / paired[label]['tokens_per_second']
                save(directory/'speed-comparison.json', dict(paired=paired, step_time_ratio=ratio,
                                                           max_ratio=s['max_paired_step_time_ratio']))
                report_only = bypass and s.get('speed_gate_mode') == 'report_only'
                if not math.isfinite(ratio) or ratio <= 0:
                    raise ValueError(f'Invalid paired timing for {label}')
                if ratio > s['max_paired_step_time_ratio'] and not report_only:
                    raise RuntimeError(f'{label} paired step time exceeds budget: {ratio:.3f}x')
        if s['recipe'] in ('swa_depth_fw_qo', *POST_FW_SPECS):
            assert config['model']['attention_window'] == s['attention_window']
            assert config['model']['sequence_length'] == s['sequence_length']
            assert config['protocol']['microbatch'] == 16 and config['protocol']['grad_accum'] == 1
            if s['recipe'] in POST_FW_SPECS:
                assert config['model']['post_fw'] and not config['model']['depth_fw']
                assert config['model']['post_fw_adapter'] == (s['recipe'] in ADAPTER_MODES)
                assert config['model']['fw_adapter_mode'] == s.get('fw_adapter_mode', 'online')
                if s['recipe'] in ADAPTER_MODES:
                    assert abs(summary['initial_dev_ce'] - s['base_dev_ce']) < .001
                    assert config['trainable_parameters'] == config['compute_estimate']['additional_parameters']
                    assert report['first_gradients']['frozen_gradients_absent']
                assert config['model']['post_fw_no_qo'] == (s['post_fw_qo'] == 'none')
                assert config['model']['post_fw_identity_qo'] == (s['post_fw_qo_init'] == 'identity')
                assert not config['model']['serial_fw'] and config['model']['depth_fw_chunk'] == s['post_fw_chunk']
                assert config['model']['post_fw_write_scale'] == s.get('post_fw_write_scale', 1.)
                assert config['model']['post_fw_inner_optimizer'] == s.get('post_fw_inner_optimizer', 'muon')
                assert config['model']['post_fw_aux_weight'] == s.get('post_fw_aux_weight', 0.)
                aux = config['model']['post_fw_aux_weight']
                online = config['model']['post_fw_online_weight']
                assert online == s.get('post_fw_online_weight', 1.-aux)
                if aux:
                    for row in rows:
                        expected = online * row['loss'] + aux * row['backbone_ce']
                        assert math.isclose(row['objective'], expected, rel_tol=1e-6)
            else:
                assert config['model']['depth_fw_qo']
        if s.get('vanilla_value_embeddings'):
            m = config['model']
            assert m['vanilla_value_embeddings'] and m['architecture'] == 'vanilla'
            assert config['compute_estimate']['value_embedding_parameters'] == ((m['depth']+1)//2)*(m['width']*m['vocab_size'] + 12*m['heads'])
            assert any(g.get('name') == 'attention_value_embeddings' for g in config['optimizer_groups'])
        if 'model_shape' in s:
            assert all(config['model'][key] == value for key, value in s['model_shape'].items())
            assert config['protocol']['microbatch'] == 8 and config['protocol']['grad_accum'] == 2
            depth = s['model_shape']['depth']
            rates = {f'residual_grad/block_{i}_rms': rows[0][f'residual_grad/block_{i}_rms']
                     for i in (1, depth//2, depth)}
            assert all(math.isfinite(value) and value > 0 for value in rates.values())
            report.update(initial_residual_grad_rms=rates, step_seconds=[row['seconds'] for row in rows])
    save(marker, report)
    return report


def finished(s, out, ckpt):
    stop = out/'STOPPED.json'
    if stop.exists():
        record = read(stop)
        assert s['recipe'] in (*VANILLA_TRIALS, *CHORD_EXPIRY_RECIPES) and record['run_id'] == s['run_id'] and record['source'] == s
        assert record['step'] == s['ce_gate']['step'] and record['passed'] is False
        assert math.isfinite(record['validation_ce']) and math.isfinite(record['baseline_ce'])
        assert not passes_quarter_gate(record['validation_ce'], record['baseline_ce'], s['ce_gate']['min_improvement'])
        # This individual run has finished its registered early-stop decision.
        # Transfer the decision and measured curve, with no model weights.
        for name in ('latest.pt', 'best.pt'):
            (ckpt/name).unlink(missing_ok=True)
        return True
    if (out/'summary.json').exists():
        summary = read(out/'summary.json')
        assert summary['complete'] and summary['source'] == s and summary['run_id'] == s['run_id']
        assert summary['steps'] == s['steps'] and summary['test_evaluated']
        for name, meta in summary['checkpoint_files'].items():
            assert (ckpt/name).stat().st_size == meta['bytes']
        return True
    if (out/'progress.json').exists():
        progress = read(out/'progress.json')
        assert progress['source'] == s and progress['run_id'] == s['run_id']
        assert all((ckpt/name).stat().st_size for name in ('latest.pt', 'best.pt'))
    return False


def main(run_id, recipe):
    runs = manifest_runs(read(ROOT/'source.json'), run_id, recipe)
    if recipe in ADAPTER_MODES:
        # Extract only vanilla, separately from this run's rolling checkpoints.
        with (ROOT/'fw-base.pt').open('wb') as base:
            subprocess.run(['tar', '-xOf', str(ROOT/ADAPTER_ARCHIVE), runs[0]['adapter_member']],
                           stdout=base, check=True, timeout=600)
    suite = recipe in SUITES
    folders = [RESULTS/s['run_id'] if suite else RESULTS for s in runs]
    reports = [preflight(s, folder) for s, folder in zip(runs, folders)]
    if recipe == SUITE:
        ref = reports[0]['first_gradients']['output_projection_norms']
        for s, report in zip(runs, reports):
            if s['recipe'] in CHORD_ARGS:
                norms = report['first_gradients']['output_projection_norms']
                ratios = [g/b for g, b in zip(norms, ref, strict=True)]
                print('CHORD_FIRST_GRAD_RATIOS', s['recipe'], ratios, flush=True)
                if max(ratios) > 10:
                    raise FloatingPointError('Chord output gradient exceeds 10x the corresponding vanilla projection')
                save(RESULTS/s['run_id']/'gradient-ratios.json', ratios)
    for s, folder in zip(runs, folders):
        if not s['formal_training']:
            continue
        ckpt = ROOT/'checkpoints'/s['run_id'] if suite else ROOT/'checkpoints'
        out = folder/'train'
        if finished(s, out, ckpt):
            continue
        save(Path('source.json'), s)
        print('RESIDUAL_PHASE formal', s['run_id'], s['recipe'], flush=True)
        print('FORMAL_TRAINING_BEGIN', s['group'], s['run_id'], flush=True)
        args = [*train_args(s), '--steps', str(s['steps']), '--evaluate-test', '--output-dir', str(out),
                '--checkpoint-dir', str(ckpt), '--formal-training', '--wandb-group', s['group'],
                '--run-id', s['run_id'], '--resume', 'auto', '--segment-seconds', str(s['checkpoint_seconds'])]
        proc = subprocess.run(args, env=environment(s))
        if proc.returncode == 85:
            return 85
        proc.check_returncode()
        assert finished(s, out, ckpt)
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
