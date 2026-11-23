import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.rank_demo_words import compact_game, differences, rank_key, scan


def trace(guesses, answer='eerie', seed=0):
    return dict(answer=answer, search_seed=seed, solved=guesses[-1] == answer,
                turns=[dict(guess=g, feedback=[2] * 5 if g == answer else [0] * 5,
                            candidates_after=1 if g == answer else 3,
                            seconds=0 if i == 0 else .1, selected_value=None,
                            forced_opener=i == 0, diagnostics={'large': 'discard me'})
                       for i, g in enumerate(guesses)])


class RankingTests(unittest.TestCase):
    def test_official_only_and_compaction(self):
        game = trace(['stare', 'serve', 'rebut'])
        game['recovery_turns'] = [{'guess': 'eerie'}]
        compact = compact_game(game, {'budget': 3, 'opener': 'stare'})
        self.assertFalse(compact['solved'])
        self.assertEqual(len(compact['turns']), 3)
        self.assertNotIn('diagnostics', compact['turns'][0])

    def test_outcomes_and_same_history_splits(self):
        games = dict(entropy=trace(['stare', 'eerie']),
                     guesses=trace(['stare', 'serve', 'eerie']),
                     win=trace(['stare', 'cigar', 'rebut']))
        result = differences(games)
        self.assertTrue(result['outcome_split'])
        self.assertEqual(result['winning_guess_gap'], 1)
        self.assertEqual(result['diverging_rounds'], 1)
        self.assertEqual(result['same_history_splits'], 1)
        self.assertEqual(result['second_guess_choices'], 3)

    def test_stopped_boards_not_counted_as_different_decisions(self):
        games = dict(entropy=trace(['stare', 'eerie']),
                     guesses=trace(['stare', 'eerie']), win=trace(['stare', 'eerie']))
        result = differences(games)
        self.assertFalse(result['outcome_split'])
        self.assertEqual(result['diverging_rounds'], 0)
        self.assertEqual(result['same_history_splits'], 0)

    def test_incomplete_trace_rejected(self):
        with self.assertRaises(ValueError):
            compact_game(trace(['stare', 'serve']), {'budget': 3, 'opener': 'stare'})

    def test_scan_pairs_seed_and_condition_and_reports_demo_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / 'games').mkdir()
            condition = 'L5_N2315_B3'
            spec = dict(length=5, size=2315, budget=3, opener='stare',
                        words=['eerie', 'serve', 'stare'], answers=['eerie'])
            (source / 'manifest.json').write_text(json.dumps(dict(conditions={condition: spec},
                search=dict(depth=1, rollouts=100, action_limit=100))), encoding='utf-8')
            for name in ('entropy', 'guesses', 'win'):
                game = trace(['stare', 'eerie'], seed=7)
                game.update(solver=name, condition=condition, answer_index=0, repeat=0)
                (source / 'games' / f'{condition}_A0_R0_{name}.json').write_text(json.dumps(game), encoding='utf-8')
            args = argparse.Namespace(size=2315, budgets=[3, 4, 6], demo_depth=1,
                                      demo_rollouts=10, demo_actions=100, demo_seed=0)
            rows, summary = scan(source, args, tuple(spec['words']))
            self.assertEqual(len(rows), 1)
            self.assertEqual(summary['incomplete_groups'], 0)
            reasons = '; '.join(rows[0]['demo_mismatches'])
            self.assertIn('rollouts=100', reasons)
            self.assertIn('search seed=7', reasons)
            # Moving only one solver to another seed must not create a false match.
            path = source / 'games' / f'{condition}_A0_R0_win.json'
            game = json.loads(path.read_text(encoding='utf-8'))
            game['search_seed'] = 8
            path.write_text(json.dumps(game), encoding='utf-8')
            rows, summary = scan(source, args, tuple(spec['words']))
            self.assertEqual(rows, [])
            self.assertEqual(summary['incomplete_groups'], 2)


if __name__ == '__main__':
    unittest.main()
