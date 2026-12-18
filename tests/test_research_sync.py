"""Offline reporting regressions. Fixtures never contact W&B or submit GPU jobs."""
import base64
import csv
from html.parser import HTMLParser
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from nanochat.experiment_logging import STEPS, BATCH_TOKENS, PROJECT
from nanochat.research_protocol import validate_attention_baseline
from research.connections.native.chord import submit as launcher
from research.connections.native.chord import run_queue
from scripts import research_sync as sync


def record(rid, baseline, points, *, complete=False, seed=42, wb='finished', job=None):
    target = STEPS * BATCH_TOKENS
    config = dict(source=dict(baseline_run=baseline, commit='fixture', seed=seed),
                  protocol=dict(steps=STEPS,batch_tokens=BATCH_TOKENS,seed=seed),
                  comparison_protocol=dict(seed=seed,architecture='vanilla',width=512,depth=8,context=2048))
    s = dict(complete=complete, tokens=max(points,default=0))
    if complete:
        s.update(training_tokens=target, final_dev_ce=points[target], training_seconds=1000)
    return sync.make_record(rid,rid,'velocity',wb,config,s,points,job or {})


class ReportsTest(unittest.TestCase):
    def test_attention_baseline_matches_serialized_optimizer_groups(self):
        baseline = json.loads((launcher.REPO/'research/baselines/vanilla-1b.json').read_text())['protocol']
        live = dict(baseline, attention='channel_normalized')
        groups = {name: dict(group) for name, group in baseline['backbone_optimizer_groups'].items()}
        live['backbone_optimizer_groups'] = groups
        for group in groups.values():
            if 'betas' in group:
                group['betas'] = tuple(group['betas'])
        validate_attention_baseline(live, baseline)
        groups['input']['betas'] = (0.9, 0.995)
        with self.assertRaisesRegex(ValueError, 'backbone_optimizer_groups'):
            validate_attention_baseline(live, baseline)

    def test_frozen_chord_records_take_precedence_over_missing_wandb_data(self):
        root = launcher.REPO/'research'
        # The same records must survive deletion from W&B and override live or scheduler entries beforehand.
        rows = sync.include_archived_runs([], root)
        self.assertEqual(sync.include_archived_runs([{'run_id': r['run_id']} for r in rows], root), rows)
        self.assertTrue(all(r['group'] == 'legacy-chord-1b' for r in rows))
        archived = {r['run_id']: r for r in rows}
        self.assertEqual(archived['9c3d50ec']['status'], '已完成')
        self.assertAlmostEqual(archived['9c3d50ec']['final_ce'], 3.2080763)
        self.assertEqual(archived['62357991']['trained_tokens'], 0)
        for rid, count, final in [('e1579b8b', 126, 3.209974706172943), ('961d9458', 125, 3.2677252292633057),
                                  ('33c7f10a', 126, 3.261841595172882)]:
            row = archived[rid]
            self.assertEqual((row['baseline_run'], row['status'], row['wandb_state']), ('aa44a2d7', '已完成', 'finished'))
            self.assertEqual((len(row['curve']), row['curve'][STEPS*BATCH_TOKENS]), (count, final))
            self.assertTrue((root/row['url']).is_file())

    def test_deleted_quarter_stop_keeps_local_observations(self):
        root = launcher.REPO/'research'
        rid = '3a25c6b4'
        records = sync.restore_quarter_stops([], root)
        row = next(r for r in records if r['run_id'] == rid)
        self.assertEqual((row['status'], row['validation_tokens'], row['baseline_run']),
                         ('主动终止', 253952000, 'a2793a7e'))
        self.assertEqual(len(row['curve']), 33)
        self.assertAlmostEqual(row['validation_ce'], 3.743414878845215)
        self.assertIsNone(row['final_ce'])
        self.assertTrue((root/row['url']).is_file())
        self.assertEqual(sync.restore_quarter_stops(records, root), records)

    def test_archived_tangent_baselines_support_offline_comparisons(self):
        root = launcher.REPO/'research'
        rows = sync.include_archived_runs([], root)
        sync.compare(rows)
        archive = {r['run_id']: r for r in rows}
        for rid, init, ce in [('aa44a2d7', 'zero', 3.207224488258362),
                              ('2e37a95d', 'projected_h0', 3.196963369846344)]:
            row = archive[rid]
            self.assertEqual(row['config']['model']['velocity_init'], init)
            self.assertEqual((len(row['curve']), row['final_ce']), (126, ce))
        self.assertAlmostEqual(archive['e1579b8b']['delta_ce'], 0.002750217914581299)
        self.assertAlmostEqual(archive['aa44a2d7']['delta_ce'], 0.010261118412017822)

    def test_initialize_manual_report_once_and_protect_malformed_sections(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp)/'REPORT.md'
            original = '# 标题\n\n预登记与手工备注。'
            report.write_text(original)
            sync.update_block(report, '', 'first')
            sync.update_block(report, '', 'second')
            self.assertEqual(report.read_text(), f'{original}\n\n{sync.BEGIN}\n\nsecond\n\n{sync.END}\n')
            for malformed in [sync.BEGIN, sync.END, sync.END+sync.BEGIN, sync.BEGIN*2+sync.END]:
                report.write_text(original + malformed)
                with self.assertRaises(ValueError):
                    sync.update_block(report, '', 'invalid')
                self.assertEqual(report.read_text(), original + malformed)

    def test_missing_remote_preserves_local_curve_and_requires_terminal_evidence(self):
        end = STEPS*BATCH_TOKENS
        src = dict(run_id='trial', run_name='test', group='study', plan='job', commit='version',
                   steps=STEPS, batch_tokens=BATCH_TOKENS, wandb_project=PROJECT)
        job = dict(source=src, ad=dict(JobStatus=4, ExitCode=0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'study/configs').mkdir(parents=True)
            cfg = record('trial', 'self', {0:10, end:3.5}, complete=True)['config']
            cfg['source'] = src
            (root/'study/configs/trial.json').write_text(json.dumps(cfg))
            (root/'study/curves.csv').write_text('run_id,tokens,validation_ce\ntrial,0,10\nother,10,9\n')
            r = sync.local_record(job, root, root)
            self.assertEqual((r['curve'],r['config'],r['final_ce']), ({0:10.},cfg,None))
            cache = dict(stamp=[12,end,3.5], points=[[0,10],[end,3.5]], performance={'training_seconds':100})
            (root/'trial.json').write_text(json.dumps(cache))
            r = sync.local_record(job, root, root)
            self.assertEqual((r['status'],r['wandb_state'],r['final_ce'],r['tokens_per_second']),
                             ('已完成','local_archive',3.5,end/100))
            for override in (dict(stopped=True), dict(ad=dict(JobStatus=2)), dict(training_failed=True),
                             dict(ad=dict(JobStatus=4, ExitCode=1)), dict(ad=dict(JobStatus=3))):
                self.assertIsNone(sync.local_record(dict(job, **override), root, root)['final_ce'])
            cache['stamp'][-1] = 3.4
            (root/'trial.json').write_text(json.dumps(cache))
            self.assertIsNone(sync.local_record(job, root, root)['final_ce'])
            with self.assertRaises(ValueError):
                sync.local_record(dict(job, source=dict(src, commit='other')), root, root)

    def test_stopped_run_without_remote_or_curve_links_to_local_summary(self):
        src = dict(run_id='trial', run_name='test', group='study', steps=STEPS,
                   batch_tokens=BATCH_TOKENS, wandb_project=PROJECT)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'study').mkdir()
            (root/'study/REPORT.md').write_text('<!-- sync:summary-only -->')
            row = sync.local_record(dict(source=src, stopped=True), root, root)
            self.assertEqual((row['status'], row['url']), ('主动终止', 'study/REPORT.md'))
            self.assertIsNone(row['final_ce'])

    def test_retired_runs_stay_in_results_without_a_new_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'failure.md').write_text('<a id="idea-velocity"></a> stopped')
            row = record('stopped','base',{100:3.8},wb='crashed',job={'stopped':True})
            with patch.object(sync, 'plot', side_effect=AssertionError):
                sync.publish([row], root)
            self.assertFalse((root/'velocity').exists())
            self.assertIn('stopped', (root/'RESULTS.csv').read_text())
            self.assertIn('stopped', (root/'index.html').read_text())
            self.assertIn('failure.md', (root/'OVERVIEW.md').read_text())
            # A new ID (including a substring of a previous ID) must still be visible.
            retry = record('stop', 'base', {}, wb='running')
            sync.publish([retry], root)
            self.assertIn('stop', (root/'velocity/REPORT.md').read_text())

    def test_matching_and_closed_group_review(self):
        end = STEPS*BATCH_TOKENS
        self.assertEqual(end,1_000_013_824)
        records = [record('base','self',{0:9,100:4,end:3.5},complete=True),
                   record('candidate','self',{100:3.9,end:3.4},complete=True),
                   record('stopped','base',{100:3.8},wb='crashed',job={'stopped':True}),
                   record('mismatch','base',{end:2},complete=True,seed=101),
                   record('unmatched','base',{110:3.8},wb='failed')]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'analysis_baselines.json').write_text(json.dumps({'candidate':'base'}))
            def reviewer(folder, stamp, rows):
                with (folder/'REPORT.md').open('a') as target:
                    target.write(f'\n<!-- reviewed: {stamp} -->\n\n**实测结论** 仅同协议排名。\n')
                return True
            sync.publish(records,root,reviewer)
            before = {p:p.read_bytes() for p in root.rglob('*') if p.is_file()}
            sync.publish(records,root,lambda *a: self.fail('Duplicate review'))
            self.assertEqual(before,{p:p.read_bytes() for p in before})
            self.assertTrue(list((root/'velocity').glob('curves-*.png')))
            self.assertEqual(len(list(csv.DictReader((root/'velocity/curves.csv').read_text().splitlines()))),8)
            leaderboard = (root/'LEADERBOARD.md').read_text()
            self.assertIn('candidate',leaderboard)
            self.assertNotIn('mismatch',leaderboard)
            self.assertNotIn('stopped',leaderboard)
            self.assertIn('已复核',(root/'OVERVIEW.md').read_text())
            self.assertAlmostEqual(records[1]['delta_ce'],-.1)
            self.assertEqual(records[1]['config']['source']['baseline_run'], 'self')
            self.assertAlmostEqual(records[2]['delta_ce'],-.2)
            self.assertIsNone(records[2]['final_ce'])
            self.assertEqual(records[2]['status'],'主动终止')
            self.assertIsNone(records[4]['delta_ce'])

    def test_portable_dashboard_progress_archive_and_rankings(self):
        target = STEPS*BATCH_TOKENS
        baseline = record('baseline','self',{100:4,target:3.1},complete=True)
        worse = record('worse','baseline',{100:4.1,target:3.2},complete=True)
        stopped = record('stopped','baseline',{100:4.5},job={'stopped':True,'stop_reason':'复核后停止'})
        failed = record('failed','baseline',{100:4.8},wb='failed')
        unmatched = record('different','baseline',{target:2.9},complete=True,seed=19)
        running = record('running','baseline',{100:3.95},wb='running')
        running.update(status='运行中',trained_tokens=12345,name='preview <script>unsafe()</script>')
        queued = record('queued','baseline',{},wb='',job={'ad':{'JobStatus':1}})
        queued['trained_tokens']=None
        records = [baseline,worse,stopped,failed,unmatched,running,queued]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            folder=root/'velocity'
            folder.mkdir()
            (folder/'REPORT.md').write_text(sync.REPORT.format(group='velocity')+
                '\n## 结论\n\n手工复核的结果。\n\n<script>alert(1)</script>\n')
            legacy = root/'legacy'
            legacy.mkdir()
            (legacy/'REPORT.md').write_text('# 历史项目不应出现在看板')
            sync.publish(records,root,synced_at='2026-11-25 12:00 CST')
            html=(root/'index.html').read_text()
            class Page(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.sections={}
                    self.current=None
                    self.images=[]
                    self.downloads={}
                def handle_starttag(self,tag,attrs):
                    a=dict(attrs)
                    if tag=='section':
                        self.current=a['id']
                        self.sections[self.current]=[]
                    if tag=='img':
                        self.images.append(a['src'])
                    if tag=='a' and 'download' in a:
                        self.downloads[a['download']]=a['href']
                    if tag=='script':
                        raise AssertionError('Unexpected executable content in static page')
                def handle_endtag(self,tag):
                    if tag=='section':
                        self.current=None
                def handle_data(self,data):
                    if self.current:
                        self.sections[self.current].append(data)
            page=Page()
            page.feed(html)
            regions={k:' '.join(v) for k,v in page.sections.items()}
            self.assertEqual(set(regions),{'overview','leaderboard','experiments','running','archive'})
            self.assertIn('手工复核的结果',regions['overview'])
            self.assertLess(regions['leaderboard'].index('baseline'),regions['leaderboard'].index('worse'))
            self.assertNotIn('different',regions['leaderboard'])
            self.assertIn('12,345 / 1,000,013,824',regions['running'])
            self.assertIn('排队',regions['running'])
            self.assertNotIn('stopped',regions['running'])
            for expected in ('stopped','复核后停止','失败','最终 CE 高于基线','手工复核的结果'):
                self.assertIn(expected,regions['archive'])
            self.assertNotIn('different',regions['archive'])
            self.assertNotIn('历史项目不应出现在看板',html)
            self.assertIn('2026-11-25 12:00 CST',html)
            self.assertTrue(page.images)
            for url in page.images:
                self.assertTrue(url.startswith('data:image/png;base64,'))
                self.assertTrue(base64.b64decode(url.split(',',1)[1]).startswith(b'\x89PNG'))
            for name in ('curves.csv','baseline.json'):
                contents=base64.b64decode(page.downloads[name].split(',',1)[1])
                source=folder/name if name.endswith('.csv') else folder/'configs'/name
                self.assertEqual(contents,source.read_bytes())

    def test_resumable_segment_and_absent_metadata(self):
        r=record('segment','self',{50:4},job={'ad':{'JobStatus':1}})
        self.assertEqual(r['status'],'等待恢复')
        self.assertIsNone(r['final_ce'])
        r=sync.make_record('other','other',None,'crashed',{}, {}, {}, {})
        self.assertEqual((r['group'],r['status']),('unassigned','失败'))
        self.assertFalse(r['protocol_id'])

    def test_ce_early_stop_is_terminal_only_for_its_own_run(self):
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        s = launcher.make_source('vanilla_writer_expiry_no_ve', 'key', STEPS, 'writer-expiry',
                                 'test', 'a2793a7e', 'fixture', data)
        rid = s['run_id']
        gate = dict(step=7750, tokens=7750*BATCH_TOKENS, run_id=rid, passed=False,
                    validation_ce=3.71, baseline_ce=3.7279356122016907)
        summary = dict(early_stop=gate, stop_reason='quarter-budget CE threshold')
        record = sync.make_record(rid, 'test', s['group'], 'finished', {'source': s},
                                  summary, {gate['tokens']: gate['validation_ce']}, {})
        self.assertEqual(record['status'], '主动终止')
        self.assertIsNone(record['final_ce'])
        self.assertEqual(record['stop_reason'], summary['stop_reason'])
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            ckpt = directory/'checkpoints'
            ckpt.mkdir()
            for name in ('latest.pt', 'best.pt'):
                (ckpt/name).touch()
            for run_id in ('another-run', rid):
                (directory/'STOPPED.json').write_text(json.dumps(dict(gate, source=s, run_id=run_id)))
                if run_id == rid:
                    self.assertTrue(run_queue.finished(s, directory, ckpt))
                    self.assertFalse(list(ckpt.iterdir()))
                else:
                    with self.assertRaises(AssertionError):
                        run_queue.finished(s, directory, ckpt)
                    self.assertTrue((ckpt/'latest.pt').is_file())

    def test_only_queries_new_project_and_caches_complete_curves(self):
        target = STEPS*BATCH_TOKENS
        summary = dict(complete=True, training_tokens=target, final_dev_ce=3.1, _step=10)
        cfg = dict(source=dict(baseline_run='self'),protocol=dict(steps=STEPS,batch_tokens=BATCH_TOKENS))
        run = SimpleNamespace(id='newrun', name='baseline',group='velocity', state='finished',config=cfg,summary=summary)
        def scan(**kwargs):
            self.assertEqual(kwargs['keys'],['tokens','dev/ce'])
            return [{'tokens':0,'dev/ce':9.5},{'tokens':target,'dev/ce':3.1}]
        run.scan_history = scan
        def runs(path,per_page):
            self.assertEqual(path,sync.ENTITY+'/nanochat-1b')
            return [run]
        fake=SimpleNamespace(Api=lambda timeout:SimpleNamespace(runs=runs))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sync.sys.modules,wandb=fake):
            root=Path(tmp)
            legacy=root/'legacy-run'
            legacy.mkdir()
            (legacy/'state.json').write_text('this directory must never be opened')
            self.assertEqual(sync.fetch(root,root/'cache')[0]['final_ce'],3.1)
            run.scan_history=lambda **kwargs:self.fail('Finished history should be cached')
            self.assertEqual(sync.fetch(root,root/'cache')[0]['validation_tokens'],target)

    def test_chord_submission_default_and_static_ablation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(launcher, 'HOME', Path(tmp)), \
                patch.object(launcher, 'submit') as submit:
            args = ['--group', 'residual-mechanisms', '--baseline-run', 'a2793a7e']
            launcher.main(args)
            default = submit.call_args.args[0]
            self.assertEqual(default, 'chord_next_bf16')
            flags = launcher.chord_args(default)
            self.assertEqual((launcher.CHORD_ARGS[default].parent/'chord.args').read_text().splitlines(), flags)
            self.assertIn('--chord-velocity-geometry=project_only', flags)
            self.assertIn('--chord-six-controls=learned_dynamic', flags)
            self.assertIn('--velocity-init=token', flags)
            launcher.main([*args, '--recipe', 'chord_scalar_bf16'])
            call = submit.call_args.args
            self.assertEqual(call[0], 'chord_scalar_bf16')
            static = launcher.chord_args(call[0], call[-1])
            self.assertEqual(set(flags) ^ set(static),
                             {'--chord-six-controls=learned_dynamic', '--chord-six-controls=static'})

    def test_active_chord_recipes_and_legacy_next(self):
        self.assertEqual(set(launcher.RECIPES), {
            *launcher.POST_FW_SPECS, 'depth_fw', 'depth_fw_qo', 'swa_depth_fw_qo', 'serial_fw',
            'vanilla_endpoint_flow',
            'vanilla_source_channel', 'vanilla_writer_expiry', 'vanilla_writer_expiry_no_ve',
            'vanilla_expiry_horizon_read', 'vanilla_frame_transport', 'vanilla_frame_write_expiry',
            'chord_scalar_bf16', 'chord_next_bf16', 'chord_expiry', 'chord_expiry_bypass', 'chord_token_sphere_only', 'chord_token_lookahead_only',
            'vanilla_baseline', 'vanilla_baseline_zero', 'native_baseline', 'vanilla_mhc', 'vanilla_attnres', 'mhc'})
        scalar = launcher.CHORD_ARGS['chord_scalar_bf16'].read_text().splitlines()
        next_args = launcher.CHORD_ARGS['chord_next_bf16'].read_text().splitlines()
        self.assertIn('--velocity-init=token', scalar)
        self.assertIn('--residual-projection-init=zero', scalar)
        self.assertIn('--chord-state-dtype=bfloat16', scalar)
        self.assertIn('--chord-soft-force-tau=0.05', scalar)
        self.assertIn('--chord-update-based', scalar)
        self.assertEqual(set(scalar) - set(next_args), {'--chord-six-controls=static'})
        self.assertEqual(set(next_args) - set(scalar), {'--chord-six-controls=learned_dynamic'})
        self.assertEqual(len(next_args), len(set(next_args)))
        legacy = launcher.CHORD_ARGS['chord_next_bf16'].parent / 'legacy/chord_next_token.args'
        self.assertEqual(legacy.read_text().splitlines(), launcher.chord_args('chord_next_bf16', geometry='project_only'))
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        for recipe in launcher.CHORD_ARGS:
            for init in launcher.VELOCITY_INITS:
                s = launcher.make_source(recipe, 'key', 0, 'test', 'test', 'self', 'commit', data, init)
                self.assertEqual(run_queue.manifest_runs(s, s['run_id'], recipe), [s])
                self.assertEqual([f for f in s['model_args'] if f.startswith('--velocity-init=')], ['--velocity-init='+init])
                self.assertEqual('velocity_projection_peak_lr' in s, init == 'projected_h0')
                self.assertEqual('velocity_embedding_peak_lr' in s, init == 'token')
        with tempfile.TemporaryDirectory() as tmp:
            for retired in ('chord', 'vanilla_next_soft', 'vanilla_next_soft_h0'):
                with self.assertRaisesRegex(ValueError, 'Unknown active recipe'):
                    launcher.submit(retired, Path(tmp), STEPS, 'velocity', retired, 'self')
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_vanilla_ve_propagates_to_smoke_and_formal_only_when_selected(self):
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        for recipe in ('vanilla_baseline', *launcher.CHORD_ARGS):
            for enabled in (True, False):
                s = launcher.make_source(recipe, 'key', STEPS, 've', recipe, 'self', 'commit', data,
                                         vanilla_value_embeddings=enabled)
                run_queue.manifest_runs(s, s['run_id'], recipe)
                self.assertEqual((s['architecture'], s['microbatch']), ('vanilla', 16))
                for smoke in (True, False):
                    self.assertEqual('--vanilla-value-embeddings' in run_queue.train_args(s, smoke=smoke), enabled)

    def test_channel_attention_logs_to_its_baseline_project(self):
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        source = launcher.make_source('vanilla_baseline', 'job', STEPS, 'channel-normalized-attention',
                                      'channel-normalized-s42-1b', 'a2793a7e', 'commit', data, channel_normalized=True)
        self.assertEqual((source['wandb_project'], source['baseline_project']), ('nanochat-1b', 'nanochat-1b'))
        self.assertEqual(run_queue.manifest_runs(source, source['run_id'], source['recipe']), [source])
        old = dict(source, wandb_project='nanochat')
        with tempfile.TemporaryDirectory() as tmp, patch.object(run_queue, 'ROOT', Path(tmp)):
            with self.assertRaisesRegex(ValueError, 'New formal runs use nanochat-1b'):
                run_queue.manifest_runs(old, old['run_id'], old['recipe'])
            (Path(tmp)/'checkpoints').mkdir()
            (Path(tmp)/'checkpoints/latest.pt').touch()
            self.assertEqual(run_queue.manifest_runs(old, old['run_id'], old['recipe']), [old])

    def test_depth_study_geometry_reaches_both_entry_points(self):
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        for depth in (32, 64, 128):
            for recipe in ('vanilla_baseline', *launcher.CHORD_ARGS):
                source = launcher.make_source(recipe, 'key', STEPS, 'depth', recipe, 'self', 'commit',
                                              data, depth_study_layers=depth)
                run_queue.manifest_runs(source, source['run_id'], recipe)
                for smoke in (True, False):
                    flags = run_queue.train_args(source, smoke=smoke)
                    for key, value in dict(depth=depth, width=256, heads=2, microbatch=8,
                                           residual_grad_every=250).items():
                        self.assertEqual(flags[flags.index('--' + key.replace('_', '-'))+1], str(value))
                if recipe in launcher.CHORD_ARGS:
                    self.assertEqual(source['velocity_init'], 'token')
                    self.assertAlmostEqual(source['control_peak_lr'], .002 * 3**.5)
                    self.assertEqual(source['chord_velocity_geometry'], 'project_only')

    def test_ambient_velocity_ablation_matches_zero_init_baseline(self):
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        args = ('chord_next_bf16', 'job', STEPS, 'chord-velocity-geometry', 'ambient', 'aa44a2d7', 'commit', data, 'zero')
        base = launcher.make_source(*args)
        ambient = launcher.make_source(*args, geometry='ambient')
        self.assertEqual(base['chord_velocity_geometry'], 'project_only')
        self.assertEqual(ambient['chord_velocity_geometry'], 'ambient')
        self.assertEqual(set(base['model_args']) ^ set(ambient['model_args']),
                         {'--chord-velocity-geometry=project_only', '--chord-velocity-geometry=ambient'})
        self.assertEqual(run_queue.manifest_runs(ambient, ambient['run_id'], ambient['recipe']), [ambient])
        with self.assertRaises(ValueError):
            launcher.chord_args('chord_token_sphere_only', geometry='ambient')

    def test_parallel_transport_changes_only_velocity_geometry(self):
        recipe = 'chord_next_bf16'
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        args = (recipe, 'job', STEPS, 'chord-velocity-geometry', 'transport', 'aa44a2d7', 'commit', data)
        for init in launcher.VELOCITY_INITS:
            baseline = launcher.make_source(*args, init, geometry='project_only')
            trial = launcher.make_source(*args, init, geometry='parallel_transport')
            self.assertEqual(set(trial['model_args']) ^ set(baseline['model_args']),
                             {'--chord-velocity-geometry=project_only', '--chord-velocity-geometry=parallel_transport'})
            self.assertEqual(run_queue.manifest_runs(trial, trial['run_id'], recipe), [trial])
            self.assertEqual(trial['paired_preflight'], 'chord_next_bf16/project_only')

    def test_fixed_zero_mu_changes_only_preview(self):
        recipe = 'chord_next_bf16'
        data = dict(data_uri='test', manifest=dict(dataset_revision='v', tokenizer={}))
        args = (recipe, 'job', STEPS, 'chord-lookahead', 'mu0', 'aa44a2d7', 'commit', data, 'zero')
        baseline = launcher.make_source(*args)
        ablation = launcher.make_source(*args, zero_mu=True)
        self.assertEqual(ablation['model_args'], [*baseline['model_args'], '--chord-zero-mu'])
        self.assertEqual(run_queue.manifest_runs(ablation, ablation['run_id'], recipe), [ablation])
        with tempfile.TemporaryDirectory() as tmp, patch.object(launcher, 'HOME', Path(tmp)), patch.object(launcher, 'submit') as submit:
            launcher.main(['--group', 'chord-lookahead', '--baseline-run', 'aa44a2d7', '--velocity-init', 'zero', '--chord-zero-mu'])
            self.assertTrue(submit.call_args.kwargs['zero_mu'])
            self.assertIsNone(submit.call_args.kwargs['geometry'])

    def test_rejected_frozen_screen_has_no_formal_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / (PROJECT + '-conditional')
            folder.mkdir()
            source = dict(run_id='candidate', formal_training=True, wandb_project=PROJECT)
            (folder/'state.json').write_text(json.dumps(dict(source=source, job='1.0')))
            (folder/'STOPPED.json').write_text(json.dumps(dict(run_id='candidate', phase='screen_rejected', formal_steps=0)))
            self.assertEqual(sync.scheduler_states(Path(tmp)), {})

    def test_suite_scheduler_uses_current_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / (PROJECT + '-residual-suite')
            (folder/'logs').mkdir(parents=True)
            runs = [dict(run_id=rid, formal_training=True, wandb_project=PROJECT) for rid in ('a','b','c')]
            (folder/'state.json').write_text(json.dumps(dict(source=dict(runs=runs), job='1.0')))
            (folder/'logs/train.1.0.out').write_text('RESIDUAL_PHASE preflight b native_baseline\n')
            ad = json.dumps([dict(ClusterId=1, ProcId=0, JobStatus=2)])
            with patch.object(sync.shutil, 'which', return_value='condor_q'), patch.object(sync.subprocess, 'check_output', return_value=ad):
                states = sync.scheduler_states(root)
            statuses = [record(rid,'self',{},wb='',job=states[rid])['status'] for rid in ('a','b','c')]
            self.assertEqual(statuses, ['排队','准备中','排队'])
            # The training process exited before its separate debug allocation was removed.
            (folder/'STOPPED.json').write_text(json.dumps(dict(run_id='b', training_exit=1, tokens=300)))
            with patch.object(sync.shutil, 'which', return_value=None):
                failed = sync.scheduler_states(root)
            b = record('b','baseline',{100:4.5},job=failed['b'])
            self.assertEqual((b['status'],b['trained_tokens']), ('失败',300))
            self.assertFalse(failed['a']['training_failed'])

    def test_suite_validates_all_before_training_and_resumes_in_order(self):
        import subprocess
        runs = [dict(run_id=key, recipe=key, group='residual-mechanisms', formal_training=True,
                     steps=STEPS, checkpoint_seconds=1800) for key in launcher.RESIDUAL_STUDY]
        report = dict(first_gradients=dict(output_projection_norms=[1.]))
        with patch.object(run_queue, 'read'), patch.object(run_queue, 'manifest_runs', return_value=runs), \
                patch.object(run_queue, 'preflight', return_value=report) as gate, patch.object(run_queue,'save'), \
                patch.object(run_queue, 'train_args', return_value=['train']), patch.object(run_queue, 'environment'), \
                patch.object(run_queue, 'finished') as finished, patch.object(run_queue.subprocess, 'run') as train:
            gate.side_effect = [report]*5 + [ValueError('last config failed')]
            with self.assertRaisesRegex(ValueError, 'last config failed'):
                run_queue.main('id', launcher.SUITE)
            train.assert_not_called()
            gate.side_effect = None
            # A completed baseline is skipped. The next entry returns a durable
            # checkpoint, so the other four may only start on a later invocation.
            finished.side_effect = [True, False]
            train.return_value = subprocess.CompletedProcess([], 85)
            self.assertEqual(run_queue.main('id', launcher.SUITE), 85)
            args = train.call_args.args[0]
            self.assertEqual(args[args.index('--run-id')+1], 'native_baseline')
            self.assertEqual(args[args.index('--resume')+1], 'auto')
            self.assertEqual(args[args.index('--segment-seconds')+1], '1800')  # Honor the pinned interval on resume.
            train.assert_called_once()

    def test_manifest_and_worker_agree_without_submission(self):
        class StopBeforeSubmit(Exception): pass
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            assets=d/'assets'
            (assets/'bundles').mkdir(parents=True)
            (assets/'bundles/transformer_engine_torch-test.whl').touch()
            parent = Mock(spec=Path)
            parent.is_file.return_value = True
            parent.stat.return_value.st_size = 500_000_001
            (assets/'gate.sub').write_text('queue 1\n')
            (d/'datasets/fineweb-edu-10bt').mkdir(parents=True)
            (d/'datasets/fineweb-edu-10bt/current-packed-cache.json').write_text(json.dumps(
                dict(ready=True,manifest=dict(training_steps=305176,dataset_revision='v',tokenizer={}),data_uri='test')))
            def fake(*args,**kwargs):
                if args[:2]==('condor_submit','-dry-run'): raise StopBeforeSubmit
                if args[0]=='condor_submit': self.fail('Real submission attempted')
                return 'commit' if args[:2]==('git','rev-parse') else ''
            with patch.multiple(launcher, run=fake, HOME=d, ASSETS=assets, STAGING=d/'staging', ADAPTER_PARENT=parent):
                for recipe in (*launcher.RECIPES, *launcher.SUITES):
                    root=d/recipe
                    root.mkdir()
                    with self.assertRaises(StopBeforeSubmit):
                        launcher.submit(recipe,root,STEPS,'velocity',recipe,
                                            '7337b20d' if recipe in launcher.CHORD_EXPIRY_RECIPES else
                                            '12b7d6bd' if recipe == 'swa_depth_fw_qo' else
                                            'a2793a7e' if recipe in launcher.POST_FW_SPECS else
                                            'ff02097b' if recipe in launcher.VE_TRIALS else
                                            'a2793a7e' if recipe in (launcher.ABLATION_SUITE, *launcher.VANILLA_TRIALS) else 'self')
                    manifest=(root/'bundles/source.json').read_text()
                    s=json.loads(manifest)
                    runs = run_queue.manifest_runs(s, s['run_id'], recipe)
                    if recipe in launcher.CHORD_EXPIRY_RECIPES:
                        self.assertEqual(s['ce_gate'], dict(step=7750, min_improvement=.05))
                        self.assertEqual(s['model_args'], launcher.chord_args('chord_next_bf16') + ['--' + recipe.replace('_','-')])
                        self.assertEqual((s['baseline_run'], s['gate_baseline_run']), ('7337b20d', 'a2793a7e'))
                    if recipe in (*launcher.VANILLA_TRIALS, *launcher.CHORD_EXPIRY_RECIPES):
                        self.assertEqual(s['max_paired_step_time_ratio'], 2.0)
                        for key, rid in [('baseline_curve', s['baseline_run']),
                                         ('gate_curve', s.get('gate_baseline_run'))]:
                            if rid:
                                reference = json.loads((launcher.REPO/s[key]).read_text())
                                self.assertEqual(reference['run_id'], rid)
                                self.assertIn(str(7750*BATCH_TOKENS), reference['ce_by_tokens'])
                    if recipe in launcher.VANILLA_TRIALS:
                        if recipe == 'vanilla_endpoint_flow':
                            self.assertNotIn('ce_gate', s)
                            self.assertEqual(s['model_variant'], 'endpoint_flow')
                            self.assertEqual(s['training_tokens'], 1_000_013_824)
                            self.assertFalse(s['vanilla_value_embeddings'])
                        else:
                            self.assertEqual(s['ce_gate'], dict(step=7750, min_improvement=.05))
                        for smoke in (True, False):
                            self.assertIn('--'+launcher.VANILLA_TRIALS[recipe].replace('_','-'), run_queue.train_args(s, smoke=smoke))
                    if recipe in ('vanilla_writer_expiry_no_ve', 'vanilla_expiry_horizon_read', 'vanilla_frame_write_expiry'):
                        self.assertIs(s['vanilla_value_embeddings'], False)
                        self.assertEqual(s['baseline_run'], 'a2793a7e')
                        self.assertEqual(s['expiry_lifetimes'], [1,4,'permanent'])
                        for smoke in (True, False):
                            self.assertNotIn('--vanilla-value-embeddings', run_queue.train_args(s, smoke=smoke))
                    if recipe in launcher.VE_TRIALS:
                        self.assertTrue(s['vanilla_value_embeddings'])
                        self.assertEqual(s['baseline_run'], 'ff02097b')
                        self.assertEqual(s['gate_baseline_run'], 'a2793a7e')
                    for member in runs:
                        self.assertEqual(member['checkpoint_seconds'], 3600)
                        self.assertEqual((member['schedule_steps'], member['steps'], member['wandb_project']),
                                         (STEPS, STEPS, PROJECT))
                    if recipe == launcher.SUITE:
                        self.assertEqual([m['architecture'] for m in runs],
                                         ['vanilla', 'native', 'vanilla', 'vanilla', 'vanilla', 'vanilla'])
                        self.assertEqual([m['baseline_run'] for m in runs], ['self', 'self'] + [s['run_id']]*4)
                        self.assertEqual([m['connection_variant'] for m in runs],
                                         ['baseline', 'baseline', 'attnres', 'mhc', 'baseline', 'baseline'])
                    if recipe == launcher.ABLATION_SUITE:
                        self.assertEqual([m['recipe'] for m in runs], list(launcher.ABLATION_ARGS))
                        self.assertEqual([m['baseline_run'] for m in runs], ['a2793a7e', s['run_id'], s['run_id']])
                        self.assertTrue(all(m['velocity_init'] == 'zero' for m in runs))
                        scalar = launcher.ABLATION_ARGS['chord_scalar_from_rest'].read_text().splitlines()
                        self.assertFalse(any(f.startswith('--chord-six-controls') or f=='--chord-update-based' for f in scalar))
                        self.assertEqual(runs[0]['model_args'], [f.replace('--velocity-init=token', '--velocity-init=zero') for f in scalar])
                    if recipe in launcher.CHORD_ARGS:
                        self.assertEqual(s['model_args'], launcher.CHORD_ARGS[recipe].read_text().splitlines())
                        self.assertEqual(s['velocity_init'], 'token')


if __name__ == '__main__':
    unittest.main()
