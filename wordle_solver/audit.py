"""Audit saved decisions without running solvers. Standard library only."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from math import isclose, sqrt
from pathlib import Path


def near(a, b):
    return isclose(a, b, rel_tol=0, abs_tol=1e-12)


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('output/main'))
    parser.add_argument('--output', type=Path, default=Path('output/audit'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input / 'manifest.json').read_text(encoding='utf-8'))
    counts = defaultdict(Counter)
    paired = defaultdict(dict)
    matched = defaultdict(dict)
    errors = []
    examples = []
    files = sorted((args.input / 'games').glob('*.json'))
    for index, path in enumerate(files):
        game = json.loads(path.read_text(encoding='utf-8'))
        condition, solver = game['condition'], game['solver']
        spec = manifest['conditions'][condition]
        stats = counts[(condition, solver)]
        stats['games'] += 1
        stats['wins'] += bool(game['solved'])
        turns = game['turns']
        if not turns or len(turns) > spec['budget'] or (turns[-1]['guess'] == game['answer']) != game['solved']:
            errors.append(dict(file=path.name, error='Official outcome or turn count inconsistent'))
        pair_key = (condition, game['answer'], game.get('repeat', 0))
        if solver in paired[pair_key]:
            errors.append(dict(file=path.name, error='Duplicate strategy/answer/repeat'))
        paired[pair_key][solver] = dict(solved=game['solved'], turns=len(turns), file=path.name)
        for turn_index, turn in enumerate(turns):
            if turn.get('forced_opener') or turn['candidates_before'] == 1:
                continue
            values = turn.get('root_values', {})
            stats['searched_decisions'] += 1
            if not values:
                errors.append(dict(file=path.name, error=f'Missing root scores at turn {turn_index+1}'))
                continue
            best = max(values.values())
            ties = sum(near(v, best) for v in values.values())
            stats['tied_best_decisions'] += ties > 1
            stats['best_score_one_decisions'] += solver == 'win' and near(best, 1)
            stats['all_scores_one_decisions'] += solver == 'win' and all(near(v, 1) for v in values.values())
            stats['total_best_ties'] += ties
            stats['total_actions'] += len(values)
            chosen = values.get(turn['guess'])
            if chosen is None or not near(chosen, best):
                errors.append(dict(file=path.name, error=f'Selected guess not a score maximum at turn {turn_index+1}'))
            diagnostics = turn.get('diagnostics', {})
            leaves = diagnostics.get('leaves', [])
            stats['sampled_leaves'] += len(leaves)
            stats['zero_sample_variance_leaves'] += sum(leaf.get('sample_variance') == 0 for leaf in leaves)
            # Leaf standard errors are descriptive, not root confidence bounds.
            stats['leaf_se_sum'] += sum(sqrt(leaf['sample_variance'] / leaf['samples'])
                                        for leaf in leaves if leaf.get('sample_variance') is not None)
            pools = diagnostics.get('action_samples', [])
            if solver in ('guesses', 'win') and pools:
                candidates = tuple(pools[0]['candidates'])
                state_key = (condition, game['answer'], game.get('repeat', 0),
                             spec['budget']-turn_index, candidates)
                matched[state_key][solver] = dict(guess=turn['guess'], actions=set(values),
                                                 ties=ties, file=path.name)
                if solver == 'win' and ties > 1 and near(best, 1) and len(examples) < 30:
                    examples.append(dict(file=path.name, turn=turn_index+1, candidates=len(candidates),
                                         selected=turn['guess'], tied_best=ties, evaluated=len(values)))
        if (index+1) % 1000 == 0:
            print(f'Read {index+1}/{len(files)} game files', flush=True)

    summaries = []
    for (condition, solver), stats in sorted(counts.items()):
        n = stats['searched_decisions']
        summaries.append(dict(condition=condition, solver=solver, **dict(stats),
                              tied_best_fraction=stats['tied_best_decisions']/n if n else None,
                              best_score_one_fraction=stats['best_score_one_decisions']/n if n and solver == 'win' else None,
                              all_scores_one_fraction=stats['all_scores_one_decisions']/n if n and solver == 'win' else None))
    pair_counts = defaultdict(Counter)
    for (condition, answer, repeat), strategies in paired.items():
        for left, right in (('guesses', 'win'), ('entropy', 'guesses'), ('entropy', 'win')):
            if left not in strategies or right not in strategies:
                errors.append(dict(file=str((condition, answer, repeat)), error=f'Missing pair {left}/{right}'))
                continue
            a, b = strategies[left], strategies[right]
            stats = pair_counts[(condition, left, right)]
            stats['pairs'] += 1
            stats['both_win'] += a['solved'] and b['solved']
            stats['both_fail'] += not a['solved'] and not b['solved']
            stats['left_only_win'] += a['solved'] and not b['solved']
            stats['right_only_win'] += b['solved'] and not a['solved']
            if a['solved'] and b['solved']:
                stats['left_fewer_guesses'] += a['turns'] < b['turns']
                stats['right_fewer_guesses'] += b['turns'] < a['turns']
                stats['equal_guesses'] += a['turns'] == b['turns']
    state_counts = defaultdict(Counter)
    for key, strategies in matched.items():
        if set(strategies) != {'guesses', 'win'}:
            continue
        a, b = strategies['guesses'], strategies['win']
        stats = state_counts[key[0]]
        stats['matched_states'] += 1
        stats['different_guesses'] += a['guess'] != b['guess']
        stats['identical_action_sets'] += a['actions'] == b['actions']
        stats['win_choice_available_to_guesses'] += b['guess'] in a['actions']
        stats['guesses_choice_available_to_win'] += a['guess'] in b['actions']
    write_csv(args.output/'decision_summary.csv', summaries)
    write_csv(args.output/'paired_outcomes.csv', [dict(condition=k[0], left=k[1], right=k[2], **dict(v)) for k,v in sorted(pair_counts.items())])
    write_csv(args.output/'matched_states.csv', [dict(condition=k, **dict(v)) for k,v in sorted(state_counts.items())])
    report = dict(files_read=len(files), issues=errors, saturation_examples=examples,
                  limitations=['No solver calls or new simulations.',
                    'Matching states are conditional on both paths reaching the same candidate set and budget.',
                    'Different sampled action sets can confound objective comparisons.',
                    'Zero variance in ten rollouts is not proof of certainty.',
                    'Leaf SE summaries are not root-score confidence intervals; shared leaves are correlated.',
                    'Paired counts are descriptive, not significance tests.'])
    (args.output/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(f'Done: {len(files)} files, {len(errors)} integrity issues. Results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
