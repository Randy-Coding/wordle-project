import json
import tempfile
import unittest
from pathlib import Path

from wordle_solver.batch import atomic_json, play, summarize
from wordle_solver.solvers import SearchConfig


class BatchTests(unittest.TestCase):
    def test_recovery_preserves_official_failure(self):
        for name in ('entropy', 'guesses', 'win'):
            result = play(name, ('stare', 'tears'), 'tears', 1,
                          SearchConfig(rollouts=2, action_limit=1), 'stare', recovery=True)
            self.assertFalse(result['solved'])
            self.assertEqual(len(result['turns']), 1)
            self.assertEqual(result['recovery_turns'][-1]['guess'], 'tears')
            self.assertEqual(result['total_guesses_until_solved'], 2)

    def test_all_solvers_complete_singleton(self):
        for name in ('entropy', 'guesses', 'win'):
            result = play(name, ('apple',), 'apple', 1, SearchConfig(rollouts=1))
            self.assertTrue(result['solved'])
            self.assertEqual(len(result['turns']), 1)

    def test_atomic_record_and_failure_summary(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'games').mkdir()
            atomic_json(root / 'manifest.json', {'conditions': {
                'test': {'length': 3, 'size': 2, 'budget': 1}}})
            game = {'condition': 'test', 'solver': 'win', 'answer': 'cat',
                    'solved': False, 'turns': [{'seconds': 0.1, 'information_bits': 1.0}]}
            atomic_json(root / 'games' / 'one.json', game)
            self.assertEqual(json.loads((root / 'games' / 'one.json').read_text()), game)
            summarize(root)
            import csv
            with (root / 'summary.csv').open(newline='') as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row['solve_rate'], '0.0')
            self.assertEqual(row['mean_guesses_wins'], '')
            self.assertEqual(row['failed'], '1')
