import unittest

from wordle_solver.batch import play
from wordle_solver.solvers import SearchConfig


class OpenerTests(unittest.TestCase):
    def test_fixed_opener_can_solve_without_search(self):
        for name in ('entropy', 'guesses', 'win'):
            result = play(name, ('stare', 'tears'), 'stare', 1, SearchConfig(), 'stare')
            self.assertTrue(result['solved'])
            self.assertEqual(len(result['turns']), 1)
            self.assertTrue(result['turns'][0]['forced_opener'])
            self.assertEqual(result['turns'][0]['seconds'], 0)

    def test_fixed_opener_consumes_budget(self):
        result = play('win', ('stare', 'tears'), 'tears', 1, SearchConfig(), 'stare')
        self.assertFalse(result['solved'])
        self.assertEqual(len(result['turns']), 1)

    def test_illegal_opener_rejected(self):
        with self.assertRaises(ValueError):
            play('win', ('tears',), 'tears', 1, SearchConfig(), 'stare')
