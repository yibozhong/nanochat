import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from nanochat.experiment_logging import PROJECT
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
                      ce_gate=dict(step=7750, min_improvement=0.06))
        self.run = Mock(id='trial1', group='candidate', config={'source': source}, summary={'complete': False})
        (folder/'configs/trial1.json').write_text(json.dumps({'source': source}))
        self.fact = dict(run_id='trial1', group='candidate', step=7750, tokens=253952000, baseline_run='vanilla',
                         baseline_ce=3.72, validation_ce=3.71, improvement=3.72-3.71, min_improvement=0.06)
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
