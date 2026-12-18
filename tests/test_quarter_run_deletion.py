import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from nanochat.experiment_logging import PROJECT, passes_quarter_gate
from scripts.research_sync import remove_quarter_stops


class QuarterRunDeletion(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.jobs = self.root/'jobs'
        folder = self.root/'candidate'
        (folder/'configs').mkdir(parents=True)
        (self.jobs/'trial').mkdir(parents=True)
        source = dict(run_id='trial1', wandb_project=PROJECT, group='candidate', formal_training=True,
                      baseline_run='vanilla', plan='trial', batch_tokens=32768,
                      ce_gate=dict(step=7750, min_improvement=0.05))
        self.run = Mock(id='trial1', group='candidate', config={'source': source}, summary={'complete': False})
        (folder/'configs/trial1.json').write_text(json.dumps({'source': source}))
        self.fact = dict(run_id='trial1', group='candidate', step=7750, tokens=253952000, baseline_run='vanilla',
                         baseline_ce=3.72, validation_ce=3.71, improvement=3.72-3.71, min_improvement=0.05)
        with (self.root/'quarter-stops.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=self.fact)
            writer.writeheader()
            writer.writerow(self.fact)
        self.stop = self.jobs/'trial/STOPPED.json'
        self.stop.write_text(json.dumps(dict(self.fact, passed=False)))
        self.curve = folder/'curves.csv'
        self.curve.write_text('run_id,tokens,validation_ce\ntrial1,253952000,3.71\n')

    def test_distinct_primary_and_quarter_baselines(self):
        source = self.run.config['source']
        source.update(baseline_run='chord', gate_baseline_run='vanilla')
        (self.root/'candidate/configs/trial1.json').write_text(json.dumps({'source': source}))
        self.assertEqual(remove_quarter_stops([self.run], self.root, self.jobs), {'trial1'})
        self.run.delete.assert_called_once()

    def test_deletes_archived_failure_only(self):
        other = Mock(id='vanilla')
        self.assertEqual(remove_quarter_stops([other, self.run], self.root, self.jobs), {'trial1'})
        self.run.delete.assert_called_once_with()
        self.assertEqual(remove_quarter_stops([other], self.root, self.jobs), set())
        other.delete.assert_not_called()

    def test_exact_cutoff_is_a_pass_even_with_float_roundoff(self):
        baseline = 3.7279356122016907
        cutoff = baseline - 0.05
        self.assertTrue(passes_quarter_gate(cutoff, baseline))
        self.assertFalse(passes_quarter_gate(math.nextafter(cutoff, math.inf), baseline))
        self.assertFalse(passes_quarter_gate(cutoff, baseline, 0.06))

    def test_strict_gain_requires_explicit_matched_manifest(self):
        baseline = self.fact['baseline_ce']
        self.assertTrue(passes_quarter_gate(math.nextafter(baseline, -math.inf), baseline, 0.))
        self.assertFalse(passes_quarter_gate(baseline, baseline, 0.))
        self.assertFalse(passes_quarter_gate(math.nextafter(baseline, math.inf), baseline, 0.))
        source = self.run.config['source']
        source.update(baseline_run='a2793a7e', ce_gate=dict(step=7750, min_improvement=0.))
        self.fact.update(baseline_run='a2793a7e', min_improvement=0., validation_ce=baseline, improvement=0.)
        self.stop.write_text(json.dumps(dict(self.fact, passed=False)))
        self.curve.write_text(f'run_id,tokens,validation_ce\ntrial1,253952000,{baseline}\n')
        with (self.root/'quarter-stops.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=self.fact)
            writer.writeheader()
            writer.writerow(self.fact)
        config_path = self.root/'candidate/configs/trial1.json'
        config_path.write_text(json.dumps({'source': source}))
        with self.assertRaises(ValueError):
            remove_quarter_stops([self.run], self.root, self.jobs)
        self.run.delete.assert_not_called()
        source['ce_gate']['strict'] = True
        config_path.write_text(json.dumps({'source': source}))
        self.assertEqual(remove_quarter_stops([self.run], self.root, self.jobs), {'trial1'})
        self.run.delete.assert_called_once_with()

    def test_earlier_receipt_when_group_has_a_new_report(self):
        (self.root/'archive').mkdir()
        (self.root/'candidate').rename(self.root/'archive/candidate')
        (self.root/'candidate').mkdir()
        (self.root/'candidate/REPORT.md').write_text('new run')
        self.assertEqual(remove_quarter_stops([self.run], self.root, self.jobs), {'trial1'})
        self.run.delete.assert_called_once_with()

    def test_completed_run(self):
        self.run.summary['complete'] = True
        with self.assertRaises(ValueError):
            remove_quarter_stops([self.run], self.root, self.jobs)
        self.run.delete.assert_not_called()

    def test_training_continued_after_gate(self):
        self.run.summary['tokens'] = 254000000
        with self.assertRaises(ValueError):
            remove_quarter_stops([self.run], self.root, self.jobs)
        self.run.delete.assert_not_called()

    def test_passed_gate(self):
        self.stop.write_text(json.dumps(dict(self.fact, passed=True)))
        with self.assertRaises(ValueError):
            remove_quarter_stops([self.run], self.root, self.jobs)
        self.run.delete.assert_not_called()

    def test_missing_endpoint(self):
        self.curve.write_text('run_id,tokens,validation_ce\ntrial1,0,10.4\n')
        with self.assertRaises(ValueError):
            remove_quarter_stops([self.run], self.root, self.jobs)
        self.run.delete.assert_not_called()
