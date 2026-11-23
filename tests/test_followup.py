import unittest

from wordle_solver.followup import reuse_entropy


class EntropyReuseTests(unittest.TestCase):
    def test_truncation_changes_outcome_not_choices(self):
        source = dict(answer='cat', answer_index=0, search_seed=0, solved=True,
                      turns=[dict(guess='car', feedback=[2, 2, 0]),
                             dict(guess='cat', feedback=[2, 2, 2])])
        result = reuse_entropy(source, {'words': ['car', 'cat']}, 1, 'new', 'old')
        self.assertFalse(result['solved'])
        self.assertEqual(result['turns'], source['turns'][:1])
        self.assertEqual(result['timing_origin'], 'original_run_per_turn_timings')
        self.assertIsNone(result['total_guesses_until_solved'])
