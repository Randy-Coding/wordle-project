import unittest
from unittest.mock import patch

from wordle_solver.core import State, partition
from wordle_solver.solvers import ExpectimaxSolver, SearchConfig


class ActionSamplingTests(unittest.TestCase):
    def test_limit_avoids_partitioning_unsampled_actions(self):
        words = ('cat', 'car', 'bar', 'bat', 'rat', 'tar')
        for objective in ('win', 'guesses'):
            with patch('wordle_solver.solvers.partition', wraps=partition) as counted:
                result = ExpectimaxSolver(objective, SearchConfig(action_limit=2, rollouts=2)).choose(
                    State(words, 1), words)
            self.assertEqual(counted.call_count, 2)
            self.assertEqual(len(result.values), 2)

    def test_sample_includes_candidate_even_at_limit_one(self):
        legal = ('xxx', 'car', 'cat')
        result = ExpectimaxSolver('win', SearchConfig(action_limit=1)).choose(
            State(('car', 'cat'), 1), legal)
        self.assertEqual(len(result.values), 1)
        self.assertIn(result.guess, ('car', 'cat'))
        self.assertEqual(result.values[result.guess], 0.5)

    def test_half_candidates_half_other_legal_guesses(self):
        words = ('car', 'cat', 'bar', 'bat')
        legal = words + ('rat', 'tar', 'art', 'arc')
        result = ExpectimaxSolver('win', SearchConfig(action_limit=4)).choose(State(words, 1), legal)
        self.assertEqual(sum(g in words for g in result.values), 2)
        self.assertLessEqual(len(result.values), 4)

    def test_no_limit_still_evaluates_all_productive_actions(self):
        legal = ('xxx', 'car', 'cat')
        result = ExpectimaxSolver('win').choose(State(('car', 'cat'), 1), legal)
        self.assertEqual(set(result.values), {'car', 'cat'})
