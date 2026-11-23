import json
import tempfile
import unittest
from pathlib import Path

import wordle_solver.batch as batch


class WorkerTests(unittest.TestCase):
    def test_task_writes_result_and_returns_small_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            previous = batch._worker_specs, batch._worker_settings
            try:
                batch._worker_specs = {'case': dict(words=('stare', 'tears'),
                    answers=['tears'], budget=1, opener='stare')}
                batch._worker_settings = dict(seed=3, depth=1, rollouts=2,
                                               action_limit=100, recovery=True)
                path = Path(folder) / 'game.json'
                result = batch.run_task(('case', 0, 0, 'win', str(path)))
                saved = json.loads(path.read_text())
                self.assertFalse(saved['solved'])
                self.assertEqual(saved['total_guesses_until_solved'], 2)
                self.assertEqual(saved['search_seed'], 3)
                self.assertNotIn('diagnostics', result)
                self.assertEqual(result['turns'], 1)
            finally:
                batch._worker_specs, batch._worker_settings = previous
