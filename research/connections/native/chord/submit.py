"""Submit nanochat-1b experiments in one sequential job on Hopper."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import sys
import subprocess
import uuid

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
HOME = Path.home()
STAGING = Path('/staging/y') / HOME.name
ASSETS = HOME / 'nanochat-runtime-assets'
sys.path.insert(0, str(REPO))
from nanochat.experiment_logging import BATCH_TOKENS, CHECKPOINT_INTERVAL_SECONDS, ENTITY, PROJECT, QUARTER_MIN_IMPROVEMENT, QUARTER_STEP, STEPS
from nanochat.research_protocol import validate_identity

# Check and ship the same pinned inputs. Reports, dashboards and past results stay on the AP.
TRAINING_INPUTS = (
    'nanochat', 'scripts', 'tests', 'pyproject.toml', 'uv.lock', 'LICENSE',
    'research/baselines', 'research/connections/references.json',
    'research/connections/runtime', 'research/connections/toolchain',
    'research/connections/*.py', 'research/connections/*.args', 'research/connections/*.sh',
    'research/connections/*LICENSE*', ':(exclude)research/connections/archive',
)
CHORD_ARGS = {
    'chord_scalar_bf16': HERE.parents[1] / 'ngpt/chord_scalar.args',
    'chord_next_bf16': HERE.parents[1] / 'ngpt/chord_next.args',
}
RESIDUAL_STUDY = ('vanilla_baseline', 'native_baseline', 'vanilla_attnres', 'vanilla_mhc', *CHORD_ARGS)
TOKEN_COMPONENTS = {'chord_token_sphere_only': HERE.parents[1] / 'ngpt/token_sphere_only.args',
                    'chord_token_lookahead_only': HERE.parents[1] / 'ngpt/token_lookahead_only.args'}
VE_TRIALS = {'vanilla_writer_expiry': 'writer_expiry'}
VANILLA_TRIALS = {**VE_TRIALS,
                  'vanilla_mean_flow': 'mean_flow',
                  'vanilla_source_channel': 'source_channel',
                  'vanilla_frame_write_expiry': 'frame_write_expiry',
                  'vanilla_frame_transport': 'frame_transport',
                  'vanilla_writer_expiry_no_ve': 'writer_expiry',
                  'vanilla_expiry_horizon_read': 'expiry_horizon_read'}
MAX_PAIRED_STEP_TIME_RATIO = 2.0
VANILLA_CURVE = 'research/baselines/vanilla-1b.json'
ADAPTER_MODES = {'full_fw_adapter': 'online', 'full_fw_adapter_static': 'static', 'full_fw_adapter_depth': 'depth'}
ADAPTER_BASE = 'a2793a7e'
ADAPTER_ARCHIVE = 'train-9090785.0-checkpoints.tar'
ADAPTER_PARENT = STAGING/'nanochat-checkpoints'/'nanochat-1b-residual-mechanisms--residual-suite-s42-1b'/ADAPTER_ARCHIVE
CHORD_EXPIRY_RECIPES = ('chord_expiry', 'chord_expiry_bypass')
# Window, chunk, write multiplier, (online CE, backbone CE) coefficients, Q/O initialization, inner optimizer.
POST_FW_SPECS = {
    **dict.fromkeys(ADAPTER_MODES, (0, 256, 1., (1., 0.), 'identity', 'muon')),
    'swa_post_fw': (256, 256, 1., (1., 0.), 'copy_final_attention', 'muon'),
    'swa_post_fw_identity_aux': (256, 256, 1., (.5, .5), 'identity', 'muon'),
    'swa_post_fw_identity_aux_sum': (256, 256, 1., (1., 1.), 'identity', 'muon'),
    # With no orthogonalization, convert the .001 controller baseline to a unit
    # SGD step on the chunk-mean loss while retaining relative token rates.
    'swa_post_fw_identity_aux_sgd': (256, 256, 1000., (.5, .5), 'identity', 'sgd'),
    'full_post_fw': (0, 256, 1., (1., 0.), None, 'muon'),
    'full_post_fw_c64': (0, 64, .5, (1., 0.), None, 'muon'),
    'full_post_fw_aux': (0, 256, 1., (.5, .5), None, 'muon'),
    'full_post_fw_identity': (0, 256, 1., (1., 0.), 'identity', 'muon'),
    'full_post_fw_identity_aux': (0, 256, 1., (.5, .5), 'identity', 'muon'),
}
RECIPES = (*RESIDUAL_STUDY, *CHORD_EXPIRY_RECIPES, *POST_FW_SPECS, 'swa_depth_fw_qo', 'vanilla_baseline_zero', 'mhc', 'depth_fw', 'depth_fw_qo', 'serial_fw', *VANILLA_TRIALS, *TOKEN_COMPONENTS)
SUITE = 'residual_suite'
ABLATION_SUITE = 'scalar_ablation_suite'
VELOCITY_INITS = ('token', 'projected_h0', 'zero')
ABLATION_ARGS = {
    'chord_scalar_from_rest': HERE.parents[1] / 'ngpt/legacy/chord_scalar_four.args',
    'chord_scalar_sphere_only': HERE.parents[1] / 'ngpt/legacy/scalar_sphere_only.args',
    'chord_scalar_lookahead_only': HERE.parents[1] / 'ngpt/legacy/scalar_lookahead_only.args',
}
DEPTH_STUDY = (32, 64, 128)
SUITES = {SUITE: RESIDUAL_STUDY, ABLATION_SUITE: tuple(ABLATION_ARGS)}


def run(*args, cwd=REPO):
    return subprocess.check_output(args, cwd=cwd, text=True, timeout=90).strip()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def chord_args(recipe, velocity_init=None, geometry=None, zero_mu=False):
    flags = (CHORD_ARGS | ABLATION_ARGS | TOKEN_COMPONENTS)[recipe].read_text().splitlines()
    if velocity_init is not None and (recipe not in CHORD_ARGS or velocity_init not in VELOCITY_INITS):
        raise ValueError('Select a six-coefficient Chord recipe and a supported initial velocity')
    if zero_mu and (recipe != 'chord_next_bf16' or velocity_init != 'zero'):
        raise ValueError('These ablations pair token-dependent Chord from rest')
    if geometry is not None and (recipe not in CHORD_ARGS or geometry not in ('ambient', 'project_only', 'parallel_transport')):
        raise ValueError('Velocity geometry requires a full six-coefficient Chord recipe')
    if geometry == 'parallel_transport' and recipe != 'chord_next_bf16':
        raise ValueError('Parallel transport uses the full token-dependent Chord recipe')
    if zero_mu:
        flags.append('--chord-zero-mu')
    if geometry is not None:
        old_flag, = (flag for flag in flags if flag.startswith('--chord-velocity-geometry='))
        flags[flags.index(old_flag)] = f'--chord-velocity-geometry={geometry}'
    if recipe == 'chord_scalar_from_rest':
        velocity_init = 'zero'
    if velocity_init is not None:
        old_flag, = (flag for flag in flags if flag.startswith('--velocity-init='))
        flags[flags.index(old_flag)] = f'--velocity-init={velocity_init}'
    return flags


def make_source(recipe, key, steps, group, name, baseline, commit, data, velocity_init=None, geometry=None, zero_mu=False, depth_study_layers=None, vanilla_value_embeddings=False, channel_normalized=False):
    if recipe in CHORD_EXPIRY_RECIPES:
        if (baseline != '7337b20d' or velocity_init or geometry or zero_mu or depth_study_layers or
                vanilla_value_embeddings or channel_normalized):
            raise ValueError('Chord expiry pairs the default token-dependent Chord with 7337b20d')
        source = make_source('chord_next_bf16', key, steps, group, name, baseline, commit, data)
        source['model_args'].append('--' + recipe.replace('_', '-'))
        source.update(recipe=recipe, chord_expiry=True, paired_preflight='chord_next_bf16', baseline_project=PROJECT,
                      baseline_curve='research/baselines/chord-1b.json', gate_baseline_run='a2793a7e',
                      gate_curve=VANILLA_CURVE,
                      ce_gate=dict(step=QUARTER_STEP, min_improvement=QUARTER_MIN_IMPROVEMENT), max_paired_step_time_ratio=MAX_PAIRED_STEP_TIME_RATIO,
                      expiry_lifetimes=[1, 4, 'permanent'],
                      expiry_groups_per_head=2, output_read='persistent_position')
        if recipe == 'chord_expiry_bypass':
            source.update(chord_expiry_bypass=True, split_write_control='2b048087', persistent_write='full_force',
                          expiry_lifetimes=[1, 4], gain_axis='original_lifetime', read_gain_init=0.)
        else:
            source['horizon_bins'] = [[1], [2, 3, 4]]
        return source
    run_id = uuid.uuid4().hex[:8]
    source = dict(commit=commit, run_id=run_id, plan=key, formal_training=bool(steps), seed=42,
        wandb_project=PROJECT, group=group, run_name=name, baseline_run=baseline, recipe=recipe,
        initialization='fresh', hopper_only=True,
        steps=steps, schedule_steps=STEPS, batch_tokens=32768, training_tokens=steps*32768,
        microbatch=16,
        data_uri=data['data_uri'],
        dataset_revision=data['manifest']['dataset_revision'], tokenizer=data['manifest']['tokenizer'],
        runtime='mhc-official-runtime-7546767.tar.gz + frozen uv.lock', checkpoint_seconds=CHECKPOINT_INTERVAL_SECONDS)
    if channel_normalized:
        source.update(channel_normalized_attention=True, baseline_project=PROJECT)
        if baseline == 'a2793a7e':
            source['baseline_curve'] = VANILLA_CURVE
    if recipe in VANILLA_TRIALS:
        paired_baseline = 'ff02097b' if recipe in VE_TRIALS else 'a2793a7e'
        if baseline != paired_baseline:
            raise ValueError(f'This recipe pairs with {paired_baseline}')
        source.update(baseline_project=PROJECT, baseline_curve=VANILLA_CURVE,
                      max_paired_step_time_ratio=MAX_PAIRED_STEP_TIME_RATIO)
        if recipe == 'vanilla_mean_flow':
            if vanilla_value_embeddings or channel_normalized:
                raise ValueError('MeanFlow is paired with plain vanilla')
            # Full 1B experiment with paired timing and CE reporting throughout.
            source.update(vanilla_value_embeddings=False,
                          mean_flow=dict(gate='token_sigmoid', gate_input='pre_norm_h', gates=15,
                                         weight_init=0., bias_init=0., initial_velocity='zero',
                                         state_dtype='bfloat16', terminal='h_plus_u_plus_f'))
        else:
            source['ce_gate'] = dict(step=QUARTER_STEP, min_improvement=QUARTER_MIN_IMPROVEMENT)
    if recipe == 'vanilla_source_channel':
        if vanilla_value_embeddings or channel_normalized:
            raise ValueError('The source channel model is paired with plain vanilla')
        source.update(channel=dict(outputs=16, rounds=4, clip=6., rms_floor=0.05, read="sender_posterior"),
                      vanilla_value_embeddings=False)
    if recipe in ('vanilla_frame_transport', 'vanilla_frame_write_expiry'):
        if vanilla_value_embeddings:
            raise ValueError('Frame transport is registered without additional embeddings')
        source.update(vanilla_value_embeddings=False, frame_init='fixed_pair_quarter_turn',
                      frame_tau=.05, frame_step_init=.125, frame_angles_radians=[-.35,.35])
    if recipe in VE_TRIALS:
        vanilla_value_embeddings = True
        source.update(baseline_curve='research/baselines/vanilla-ve-1b.json',
                      gate_baseline_run='a2793a7e', gate_curve=VANILLA_CURVE)
    if recipe == 'vanilla_frame_write_expiry':
        source.update(frame_control='2d390a25', expiry_horizon_control='1c26e3e8',
                      rotation_normalization='full_branch_rms', permanent_readout='first_frame_axis')
    if recipe in ('vanilla_expiry_horizon_read', 'vanilla_frame_write_expiry'):
        if vanilla_value_embeddings:
            raise ValueError('The expiry horizon trial is paired on the plain vanilla backbone')
        source.update(writer_expiry_control='1f957f89', horizon_bins=[[1], [2,3,4]])
    if VANILLA_TRIALS.get(recipe) in ('writer_expiry', 'expiry_horizon_read', 'frame_write_expiry'):
        source.update(vanilla_value_embeddings=vanilla_value_embeddings, expiry_lifetimes=[1,4,'permanent'], output_read='permanent', expiry_groups_per_head=2)
    width = 512
    if depth_study_layers is not None:
        if depth_study_layers not in DEPTH_STUDY or recipe not in ('vanilla_baseline', *CHORD_ARGS):
            raise ValueError('Depth study requires a vanilla backbone and 32, 64 or 128 layers')
        width = 256
        source.update(model_shape=dict(depth=depth_study_layers, width=width, heads=2),
                      microbatch=8, residual_grad_every=250)
    if vanilla_value_embeddings:
        if recipe not in ('vanilla_baseline', *VE_TRIALS, *CHORD_ARGS):
            raise ValueError('Select the vanilla baseline, static Chord or token-dependent Chord for VE')
        source['vanilla_value_embeddings'] = True
    native = recipe in ('native_baseline', 'mhc')
    variant = {'vanilla_attnres': 'attnres', 'vanilla_mhc': 'mhc', 'mhc': 'mhc'}.get(recipe, 'baseline')
    streams = 4 if variant == 'mhc' else 1
    arch, backend, window = ('native', 'fa3', 'SSSL') if native else ('vanilla', 'fa2', 'L')
    if recipe in POST_FW_SPECS:
        attention_window, chunk, write_scale, (online_weight, aux_weight), qo_init, inner = POST_FW_SPECS[recipe]
        if attention_window:
            backend, window = 'fa3', 'S'
        source.update(attention_window=attention_window, sequence_length=2048)
        if baseline == 'a2793a7e':
            source.update(baseline_project=PROJECT, baseline_curve=VANILLA_CURVE)
    if recipe == 'swa_depth_fw_qo':
        if baseline != '12b7d6bd':
            raise ValueError('SWA Depth FW uses the matched packed 2K full-KV run 12b7d6bd')
        # The SDPA flash-only backend cannot dispatch a local attention mask.
        backend, window = 'fa3', 'S'
        source.update(attention_window=256, sequence_length=2048, baseline_project=PROJECT,
                      baseline_curve='research/baselines/depth-fw-qo-1b.json')
    source.update(architecture=arch, attention_backend=backend, window_pattern=window,
                  connection_variant=variant, streams=streams, matched_backbone_init=True,
                  residual_projection_init='zero', output_projection_actual_std=0.)
    if recipe in CHORD_ARGS or recipe in ABLATION_ARGS or recipe in TOKEN_COMPONENTS:
        flags = chord_args(recipe, velocity_init, geometry, zero_mu)
        options = dict(flag[2:].split('=', 1) for flag in flags if '=' in flag)
        source.update(model_args=flags, velocity_init=options['velocity-init'],
                      model_variant=options.get('chord-six-controls', options.get('ngpt-velocity-mode', options['residual-dynamics'])),
                      residual_projection_init=options['residual-projection-init'],
                      control_peak_lr=.008*.25*(768/width)**.5)
        if recipe in CHORD_ARGS:
            source.update(residual_update='split(force / sqrt(mean(force^2) + 0.05^2))',
                          chord_controls=options['chord-six-controls'], chord_velocity_geometry=options['chord-velocity-geometry'])
            if source['velocity_init'] == 'projected_h0':
                source.update(velocity_projection_weight_std=.02/width**.5, velocity_projection_optimizer='muon',
                              velocity_projection_peak_lr=.02*.25)
            elif source['velocity_init'] == 'token':
                source.update(velocity_embedding_optimizer='adamw', velocity_embedding_peak_lr=.3*.25*(768/width)**.5)
        if recipe == 'chord_next_bf16':
            source.update(next_run='2574b7dc', next_source='lululu39/NextTransformer@b8bbfa41d8ab4b31eb5447cbde6271fe84074b78',
                          modulation_scale_init=.01, paired_preflight='chord_scalar_bf16')
            if source['chord_velocity_geometry'] == 'parallel_transport':
                source['paired_preflight'] = 'chord_next_bf16/project_only'
            if zero_mu:
                source['paired_preflight'] = 'chord_next_bf16/' + source['chord_velocity_geometry']
                source['chord_zero_mu'] = True
        if recipe in TOKEN_COMPONENTS:
            source.update(model_variant=recipe, chord_controls='token_dependent',
                          modulation_scale_init=.01)
    else:
        flags = [f'--variant={variant}', f'--architecture={arch}', f'--streams={streams}',
                 f'--attention-backend={backend}', f'--window-pattern={window}', '--residual-projection-init=zero']
        if variant == 'attnres':
            flags += ['--attnres-block-size=2']
        if variant == 'mhc':
            flags += ['--connection-backend=nvidia', '--sinkhorn-iterations=20']
        if recipe == 'mhc':
            flags = (HERE/'mhc.args').read_text().splitlines()
        source.update(model_args=flags, model_variant='channel_normalized' if channel_normalized else variant)
        if recipe in POST_FW_SPECS:
            flags.extend(['--post-fw', f'--attention-window={attention_window}',
                          f'--fw-chunk={chunk}', f'--post-fw-write-scale={write_scale}',
                          f'--post-fw-online-weight={online_weight}', f'--post-fw-aux-weight={aux_weight}'])
            if inner == 'sgd':
                flags.append('--post-fw-inner-optimizer=sgd')
                source.update(post_fw_sgd_base_lr=.001*write_scale)
            source.update(model_variant='post_fw', post_fw_reference='b9903f95',
                          post_fw_reference_commit='04f4e85723ac4ac073a080310abc714b1087cf4d',
                          post_fw_position='after_backbone_before_final_norm',
                          post_fw_heads=4, post_fw_head_width=128, post_fw_hidden_per_head=512,
                          post_fw_chunk=chunk, post_fw_write_scale=write_scale,
                          post_fw_online_weight=online_weight, post_fw_aux_weight=aux_weight,
                          post_fw_init_rank=32, post_fw_inner_lr=.001,
                          post_fw_inner_optimizer=inner, post_fw_momentum='learned_per_head',
                          post_fw_muon_steps=0 if inner == 'sgd' else 5,
                          post_fw_meta_gradient='full', post_fw_loss='softcapped_ntp',
                          post_fw_softcap=15., post_fw_final_norm='vanilla_rmsnorm',
                          post_fw_qo='private' if qo_init else 'none', post_fw_qo_init=qo_init,
                          post_fw_read_scale='per_head_silu',
                          post_fw_query_norm='unit_l2', post_fw_rope_dim=64, post_fw_rope_theta=1000000)
            # Read gate and projection initialization are independent of the attention window.
            if qo_init in (None, 'identity'):
                if baseline != 'a2793a7e':
                    raise ValueError('Zero-gated post-FW compares against vanilla a2793a7e')
                flags.append('--post-fw-identity-qo' if qo_init == 'identity' else '--post-fw-no-qo')
                source.update(post_fw_read_gate_init='zero')
            if recipe in ADAPTER_MODES:
                mode = ADAPTER_MODES[recipe]
                # All stage-two points compare to the *completed* frozen base.
                source.pop('baseline_curve')
                source.pop('output_projection_actual_std')
                flags.append('--fw-adapter-base=../fw-base.pt')
                flags.append(f'--fw-adapter-mode={mode}')
                source.update(initialization='fresh_adapter_on_frozen_vanilla', matched_backbone_init=False,
                              fw_adapter_mode=mode, post_fw_updates_per_sequence=0 if mode == 'static' else 2047//chunk,
                              adapter_base=ADAPTER_BASE, adapter_base_step=STEPS,
                              adapter_archive=ADAPTER_ARCHIVE, adapter_member=f'checkpoints/{ADAPTER_BASE}/latest.pt',
                              replay_training_rows=steps*BATCH_TOKENS//2048,
                              base_dev_ce=3.2926530242, base_test_ce=3.2793822698,
                              post_fw_position='after_final_norm_before_frozen_head', trainable='fw_only')
                if mode != 'online':
                    source['adapter_control_run'] = '483a37a4'
                if mode == 'static':
                    source.update(post_fw_meta_gradient='disabled', post_fw_muon_steps=0,
                                  post_fw_momentum='disabled', post_fw_inner_lr=0.)
                if mode == 'depth':
                    source.update(adapter_input_layers=8, adapter_depth_queries=1,
                                  adapter_depth_mix='attention_on_fw_outputs', adapter_gate_source='last_layer')
        if recipe == 'serial_fw':
            flags.append('--serial-fw')
            source.update(model_variant='serial_fw', serial_fw_reference='795ca7bc',
                          serial_fw_position='after_final_attention_before_mlp',
                          serial_fw_heads=4, serial_fw_head_width=128, serial_fw_hidden_per_head=1024,
                          serial_fw_chunk=256, serial_fw_init_rank=64, serial_fw_inner_lr=.001,
                          serial_fw_muon_steps=5, serial_fw_meta_gradient='full',
                          serial_fw_private_qo_std=.02, serial_fw_query_reference_dim=192,
                          serial_fw_rope_dim=64, serial_fw_rope_theta=1000000)
        if recipe == 'swa_depth_fw_qo':
            flags.append(f"--attention-window={source['attention_window']}")
        if recipe in ('depth_fw', 'depth_fw_qo', 'swa_depth_fw_qo'):
            flags.append('--depth-fw')
            source.update(model_variant='depth_fw', depth_fw_chunk=256, depth_fw_hidden=1344,
                          depth_fw_heads=1, depth_fw_init_rank=64, depth_fw_inner_lr=.001,
                          depth_fw_muon_steps=5, depth_fw_meta_gradient='full')
            if recipe in ('depth_fw_qo', 'swa_depth_fw_qo'):
                flags.append('--depth-fw-qo')
                source.update(depth_fw_qo=True, depth_fw_qo_init='copy_final_attention',
                              depth_fw_o_position='after_depth_mix')
        if recipe in VANILLA_TRIALS:
            source['model_variant'] = VANILLA_TRIALS[recipe]
    return source


def submit(recipe, root, steps, group, name, baseline, velocity_init=None, *, geometry=None, zero_mu=False, depth_study_layers=None, vanilla_value_embeddings=False, channel_normalized=False):
    if recipe not in (*RECIPES, *SUITES):
        raise ValueError(f'Unknown active recipe: {recipe}')
    if recipe in VE_TRIALS:
        vanilla_value_embeddings = True
    if channel_normalized and (recipe != 'vanilla_baseline' or depth_study_layers or vanilla_value_embeddings):
        raise ValueError('The channel-normalized attention comparison uses vanilla packed NTP')
    if velocity_init is not None and (recipe not in CHORD_ARGS or velocity_init not in VELOCITY_INITS):
        raise ValueError('--velocity-init applies only to individual six-coefficient Chord recipes')
    if geometry is not None or zero_mu:
        chord_args(recipe, velocity_init, geometry, zero_mu)
    if recipe == SUITE and baseline != 'self':
        raise ValueError('The residual suite pairs its own baseline runs')
    if recipe == ABLATION_SUITE and baseline == 'self':
        raise ValueError('Select the paired vanilla baseline run for Scalar Chord ablations')
    if depth_study_layers and (recipe not in ('vanilla_baseline', *CHORD_ARGS)):
        raise ValueError('Depth study requires one vanilla-backbone FineWeb run')
    if vanilla_value_embeddings and (recipe not in ('vanilla_baseline', *VE_TRIALS, *CHORD_ARGS)):
        raise ValueError('Vanilla VE requires an individual vanilla-backbone NTP recipe')
    key = root.name
    ad_key = 'NativeMhcKey' if recipe == 'mhc' else 'VanillaChordKey'
    if (root/'state.json').exists():
        state = json.loads((root/'state.json').read_text())
        pinned = state['source']
        if recipe in CHORD_ARGS and pinned.get('model_args') != chord_args(recipe, velocity_init, geometry, zero_mu):
            raise ValueError('This job directory has different Chord controls or initial velocity; choose a distinct --name')
        if pinned.get('model_shape', {}).get('depth') != depth_study_layers:
            raise ValueError('This job directory belongs to another model depth')
        if bool(pinned.get('channel_normalized_attention')) != channel_normalized:
            raise ValueError('This job directory has a different attention kernel')
        if bool(pinned.get('vanilla_value_embeddings')) != vanilla_value_embeddings:
            raise ValueError('This job directory has a different VE configuration')
        if (pinned['recipe'], pinned['group'], pinned['run_name'], pinned['baseline_run']) != (recipe, group, name, baseline):
            raise ValueError('This job directory belongs to a different configuration; choose a distinct --name')
        print(state['job'], state['wandb_url'])
        return
    assert not any((root/marker).exists() for marker in ('submission-intent.json','STOPPED','STOPPED.json'))
    assert not json.loads(run('condor_q', '-constraint', f'{ad_key} == "{key}"', '-json') or '[]')
    assert not run('git', 'status', '--porcelain', '--', *TRAINING_INPUTS), 'Commit training code before creating the archive'
    for d in ('bundles','logs','results'):
        (root/d).mkdir(exist_ok=True)
    bundles = root/'bundles'
    commit = run('git','rev-parse','HEAD')
    run('git','archive','--prefix=nanochat-src/','-o',str(bundles/'source.tar'),commit,'--',*TRAINING_INPUTS)
    shutil.copy2(HERE/'train.sh', root/'train.sh')
    wheel, = (ASSETS/'bundles').glob('transformer_engine_torch-*.whl')
    (bundles/wheel.name).symlink_to(wheel)
    data = json.loads((HOME/'datasets/fineweb-edu-10bt/current-packed-cache.json').read_text())
    assert data['ready'] and data['manifest']['training_steps'] >= STEPS
    if recipe in SUITES:
        sources = []
        for member in SUITES[recipe]:
            suffix = '-zero-s42-1b' if recipe == SUITE else '-v0zero-s42-1b'
            member_name = member.replace('_', '-') + ('-six' if member in CHORD_ARGS else '') + suffix
            reference = baseline
            if (recipe == SUITE and member not in RESIDUAL_STUDY[:2]) or (recipe == ABLATION_SUITE and sources):
                reference = sources[0]['run_id']
            sources.append(make_source(member, key, steps, group, member_name, reference, commit, data))
        run_id = sources[0]['run_id']
        source = dict(recipe=recipe, run_id=run_id, group=group, run_name=name, baseline_run=baseline, runs=sources)
    else:
        source = make_source(recipe, key, steps, group, name, baseline, commit, data, velocity_init,
                             geometry, zero_mu, depth_study_layers, vanilla_value_embeddings, channel_normalized)
        run_id = source['run_id']
    job_args = f'{run_id} {recipe}'
    save(bundles/'source.json', source)
    # Use the current site's container, transfer plugins, encrypted auth and pool settings.
    # Keep final checkpoints in staging. Condor separately handles exit-85 restarts.
    large_checkpoints = bool(recipe in CHORD_EXPIRY_RECIPES or recipe in
                             ('vanilla_mean_flow', 'vanilla_source_channel', 'depth_fw_qo', 'serial_fw', 'swa_depth_fw_qo', *POST_FW_SPECS)
                             or depth_study_layers or vanilla_value_embeddings)
    if recipe in ADAPTER_MODES:
        assert ADAPTER_PARENT.is_file() and ADAPTER_PARENT.stat().st_size > 500_000_000
        parent_uri = 'osdf:///chtc' + str(ADAPTER_PARENT)
    collection = 'nanochat-checkpoints'
    if vanilla_value_embeddings:
        collection = 'nanochat-1b-vanilla-ve'
    elif depth_study_layers:
        collection = 'nanochat-1b-depth-stability'
    archive_dir = STAGING / collection / key
    archive_dir.mkdir(parents=True, exist_ok=True)
    archive = f'osdf:///chtc{archive_dir}/train-$(Cluster).$(Process)-checkpoints.tar'
    lines = []
    for line in (ASSETS/'gate.sub').read_text().splitlines():
        if line.startswith('queue '):
            continue
        line = line.replace('validate.sh', 'train.sh').replace('logs/stream.', 'logs/train.')
        line = line.replace('DepthDiagnosticKey', ad_key).replace('depth-diagnostic-20261103', key)
        line = line.replace('nanochat-depth-diagnostic', key)
        if line.startswith('transfer_input_files'):
            line = line.replace('bundles/gate-data.tar,bundles/inputs.sha256', data['data_uri']+','+str(HOME/'.netrc'))
            if recipe in ADAPTER_MODES:
                line += ',' + parent_uri
        elif large_checkpoints and line.startswith('request_memory'):
            line = 'request_memory = 32GB'
        elif large_checkpoints and line.startswith('gpus_minimum_memory'):
            line = 'gpus_minimum_memory = 78000M'
        elif line.startswith('request_disk'):
            line = 'request_disk = 100GB' if recipe in SUITES else 'request_disk = 80GB'
        elif line.startswith('require_gpus'):
            line = line.replace('(Capability == 9.0)', '(Capability == 9.0 && regexp("H100|H200",DeviceName))')
            if large_checkpoints:
                line = line.replace('GlobalMemoryMb >= 22000', 'GlobalMemoryMb >= 78000')
        elif line.startswith('transfer_output_files'):
            line = 'transfer_output_files = results.tar,checkpoints.tar'
        elif line.startswith('transfer_output_remaps'):
            line = f'transfer_output_remaps = "results.tar=results/train-$(Cluster).$(Process).tar;checkpoints.tar={archive}"'
        lines.append(line)
    lines += [f'arguments = {job_args}', 'checkpoint_exit_code = 85',
              'transfer_checkpoint_files = checkpoints.tar,results.tar', f'encrypt_input_files = {HOME}/.netrc',
              '+InteractiveJob = true', 'on_exit_hold = (ExitBySignal == true) || ((ExitCode != 0) && (ExitCode != 85))',
              'hold = true', 'queue 1']
    (root/'train.sub').write_text('\n'.join(lines)+'\n')
    run('condor_submit','-dry-run','dry-run.ad','train.sub',cwd=root)
    state = dict(run_id=run_id, source=source, status='intent',
                 wandb_url=f"https://wandb.ai/{ENTITY}/{source.get('wandb_project', PROJECT)}/runs/{run_id}" if steps else None)
    save(root/'submission-intent.json', state)
    job = run('condor_submit','-terse','train.sub',cwd=root).split()[0]
    state.update(job=job,status='held_for_audit')
    save(root/'state.json',state)
    ad, = json.loads(run('condor_q',job,'-json'))
    assert ad['JobStatus']==5 and not ad.get('NumJobStarts',0) and ad['Args']==job_args
    assert ad[ad_key]==key and ad['RequestGPUs']==1 and ad['RequestDisk']==(100 if recipe in SUITES else 80)*1024**2
    assert ad['RequestMemory']==(32768 if large_checkpoints else 16384) and ad['RequestCpus']==2 and ad['InteractiveJob']
    assert 'H100|H200' in ad['RequireGPUs'] and ad['GPUsMinCapability']==9
    assert data['data_uri'] in ad['TransferInput'] and 'nanochat-uv-v4.sif' in ad['TransferInput']
    if recipe in ADAPTER_MODES:
        assert parent_uri in ad['TransferInput'].split(',')
    assert 'source.tar' in ad['TransferInput'] and '.netrc' in ad['EncryptInputFiles']
    checkpoint_name = f'train-{job}-checkpoints.tar'
    assert f'checkpoints.tar=osdf:///chtc{archive_dir}/{checkpoint_name}' in ad['TransferOutputRemaps'].split(';')
    if large_checkpoints:
        assert ad['GPUsMinMemory'] >= 78000
    assert ad['SuccessCheckpointExitCode']==85
    assert set(ad['TransferCheckpoint'].split(','))==set(ad['TransferOutput'].split(','))=={'checkpoints.tar','results.tar'}
    save(root/'submission-verified.json',{k:ad[k] for k in ('ClusterId','ProcId','Args','RequireGPUs','TransferInput','RequestMemory','RequestDisk','TransferCheckpoint','EncryptInputFiles')})
    (root/'results'/checkpoint_name).symlink_to(archive_dir/checkpoint_name)
    run('condor_release',job)
    state['status']='submitted'
    save(root/'state.json',state)
    print(job, state['wandb_url'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', choices=(*RECIPES, *SUITES), default='chord_next_bf16',
                        help='Default: token-dependent Chord. Select chord_scalar_bf16 for the static ablation.')
    parser.add_argument('--velocity-init', choices=VELOCITY_INITS,
                        help='Chord initial velocity: token table (default), transform of normalized h0, or zero')
    ablation = parser.add_mutually_exclusive_group()
    parser.add_argument('--chord-zero-mu', action='store_true', help='Fix lookahead to zero in both sublayers; keep the selected velocity writes')
    ablation.add_argument('--parallel-transport', dest='geometry', action='store_const', const='parallel_transport', help='Carry the old velocity along the short great-circle arc before splitting the chord')
    ablation.add_argument('--ambient-velocity', dest='geometry', action='store_const', const='ambient', help='Write velocity in ambient space')
    ablation.add_argument('--project-only', dest='geometry', action='store_const', const='project_only', help='Project the velocity into the new tangent plane (default for six-control Chord)')
    parser.add_argument('--channel-normalized-attention', action='store_true')
    parser.add_argument('--vanilla-value-embeddings', action='store_true',
                        help='Inject native alternating per-layer value embeddings on the vanilla backbone')
    parser.add_argument('--depth-study-layers', choices=DEPTH_STUDY, type=int,
                        help='Full-attention depth study at width 256, two heads and microbatch eight')
    parser.add_argument('--group', required=True, help='Research question slug, shared by its configurations')
    parser.add_argument('--name', help='Configuration name (defaults to recipe, seed and budget)')
    parser.add_argument('--baseline-run', required=True, help='nanochat-1b baseline ID or self')
    parser.add_argument('--debug-only', action='store_true', help='Local checks only, without a W&B run')
    args = parser.parse_args(argv)
    if args.velocity_init and args.recipe not in CHORD_ARGS:
        parser.error('--velocity-init requires an individual six-coefficient Chord recipe')
    steps = 0 if args.debug_only else STEPS
    suffix = ''
    if args.geometry and args.recipe not in CHORD_ARGS:
        parser.error('Choose an individual six-coefficient Chord recipe for velocity geometry')
    if args.geometry == 'parallel_transport' and args.recipe != 'chord_next_bf16':
        parser.error('--parallel-transport uses --recipe chord_next_bf16')
    if args.chord_zero_mu and (args.recipe != 'chord_next_bf16' or args.velocity_init != 'zero'):
        parser.error('These Chord ablations use --recipe chord_next_bf16 --velocity-init zero')
    if args.recipe in CHORD_ARGS:
        flags = chord_args(args.recipe, args.velocity_init, args.geometry, args.chord_zero_mu)
        velocity, = (f.split('=', 1)[1] for f in flags if f.startswith('--velocity-init='))
        geometry, = (f.split('=', 1)[1] for f in flags if f.startswith('--chord-velocity-geometry='))
        suffix += '-six-' + velocity.replace('_', '-') + '-' + geometry.replace('_', '-')
        if args.chord_zero_mu:
            suffix += '-mu0'
    if args.channel_normalized_attention:
        suffix += '-channel-normalized'
    if args.vanilla_value_embeddings:
        suffix += '-ve'
    if args.depth_study_layers:
        suffix += f'-d{args.depth_study_layers}-w256'
    name = args.name or args.recipe.replace('_', '-') + suffix + '-s42-1b'
    group, name, baseline = validate_identity(args.group, name, args.baseline_run)
    slug = re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')
    if not slug:
        parser.error('The configuration name needs an ASCII letter or digit for its job directory')
    key = f'{PROJECT}-{group}--{slug}' + ('-debug' if args.debug_only else '')
    root = HOME / 'nanochat-experiments' / key
    root.mkdir(parents=True, exist_ok=True)
    with (root/'submit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        submit(args.recipe, root, steps, group, name, baseline, args.velocity_init,
               geometry=args.geometry, zero_mu=args.chord_zero_mu, depth_study_layers=args.depth_study_layers,
               vanilla_value_embeddings=args.vanilla_value_embeddings,
               channel_normalized=args.channel_normalized_attention)


if __name__ == '__main__':
    main()
