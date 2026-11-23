import unittest
from unittest.mock import patch

from wordle_solver.core import State, feedback
from wordle_solver.solvers import EntropySolver, ExpectimaxSolver, SearchConfig


class SolverTests(unittest.TestCase):
    def test_repeated_letters(self):
        self.assertEqual(feedback('allee', 'apple'), (2, 1, 0, 0, 2))
        self.assertEqual(feedback('eerie', 'serve'), (0, 2, 2, 0, 2))

    def test_filter_preserves_actual_answer(self):
        words = ('apple', 'ample', 'angle', 'apply')
        for guess in words:
            for answer in words:
                state = State(words, 6).observe(guess, feedback(guess, answer))
                self.assertIn(answer, state.candidates)
                self.assertEqual(state.remaining, 5)

    def test_two_answers_exact_objectives(self):
        words = ('car', 'cat')
        win = ExpectimaxSolver('win').choose(State(words, 1), words)
        guesses = ExpectimaxSolver('guesses').choose(State(words, 1), words)
        self.assertEqual(win.values, {'car': 0.5, 'cat': 0.5})
        self.assertEqual(guesses.values, {'car': -1.5, 'cat': -1.5})
        self.assertEqual(EntropySolver().choose(State(words, 2), words).values,
                         {'car': 1.0, 'cat': 1.0})

    def test_information_only_guess_cannot_win_on_last_turn(self):
        legal = ('car', 'cat', 'bar')
        result = ExpectimaxSolver('win').choose(State(('car', 'cat'), 1), legal)
        self.assertEqual(result.values['bar'], 0.0)
        self.assertIn(result.guess, ('car', 'cat'))

    def test_singleton_requires_guess(self):
        for solver in (EntropySolver(), ExpectimaxSolver('win'), ExpectimaxSolver('guesses')):
            result = solver.choose(State(('apple',), 1), ('apple',))
            self.assertEqual(result.guess, 'apple')

    def test_planners_do_not_call_entropy_solver(self):
        words = ('light', 'might', 'right', 'sight', 'fight', 'eight')
        with patch.object(EntropySolver, 'choose', side_effect=AssertionError('Entropy dependency')):
            for objective in ('win', 'guesses'):
                result = ExpectimaxSolver(objective, SearchConfig(rollouts=3)).choose(State(words, 3), words)
                self.assertGreater(result.leaf_rollouts, 0)
                self.assertIn(result.guess, words)

    def test_reproducible_and_modular_settings(self):
        words = ('light', 'might', 'right', 'sight', 'fight', 'eight')
        for depth in (1, 2):
            config = SearchConfig(depth=depth, rollouts=3, action_limit=3, seed=7)
            first = ExpectimaxSolver('guesses', config).choose(State(words, 2), words)
            second = ExpectimaxSolver('guesses', config).choose(State(words, 2), words)
            self.assertEqual(first.values, second.values)
            self.assertLessEqual(len(first.values), 3)


if __name__ == '__main__':
    unittest.main()
