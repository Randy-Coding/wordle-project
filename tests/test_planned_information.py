import unittest

from wordle_solver.core import State
from wordle_solver.solvers import EntropySolver, ExpectimaxSolver, SearchConfig


class PlannedInformationTests(unittest.TestCase):
    def test_last_turn_matches_feedback_entropy(self):
        words=('car','cat','bar','bat')
        state=State(words,1)
        greedy=EntropySolver().choose(state,words)
        planned=ExpectimaxSolver('information',SearchConfig(action_limit=None,rollouts=3)).choose(state,words)
        for word in words:
            self.assertAlmostEqual(greedy.values[word],planned.values[word])

    def test_singleton_has_no_uncertainty_but_is_guessed(self):
        result=ExpectimaxSolver('information').choose(State(('cat',),2),('cat',))
        self.assertEqual(result.guess,'cat')
        self.assertEqual(result.values['cat'],0)

    def test_score_bounded_by_initial_uncertainty(self):
        from math import log2
        words=('light','might','right','sight','fight','eight')
        for depth in (1,2):
            result=ExpectimaxSolver('information',SearchConfig(depth=depth,rollouts=3,action_limit=None)).choose(State(words,3),words)
            for value in result.values.values():
                self.assertGreaterEqual(value,0)
                self.assertLessEqual(value,log2(len(words))+1e-10)
