import unittest

from wordle_solver.calibrate import quality


class CalibrationTests(unittest.TestCase):
    def test_exact_common_continuation(self):
        words = ('car', 'cat')
        self.assertEqual(quality(words, words, 'car', 1, 'win'), 0.5)
        self.assertEqual(quality(words, words, 'car', 2, 'win'), 1.0)
        self.assertEqual(quality(words, words, 'car', 1, 'guesses'), -1.5)
