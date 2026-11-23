"""Rank saved matched Wordle games for a presentation; never run a solver.

Run from the repository root:
  python scripts/rank_demo_words.py --source output/main --output output/demo_candidates
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

NAMES = ('entropy', 'guesses', 'win')
ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DICTIONARY = ROOT / 'wordle_resources/wordle_repo/math/data/shared/words/mystery.txt'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def compact_game(game, spec):
    """Drop root scores, search trees and recovery immediately after each read."""
    turns = game['turns']
    if not turns or len(turns) > spec['budget']:
        raise ValueError('Empty or over-budget official trace')
    if turns[0]['guess'] != spec['opener'] or not turns[0].get('forced_opener'):
        raise ValueError('Trace does not start with the manifest fixed opener')
    solved = game['solved']
    if type(solved) is not bool or solved != (turns[-1]['guess'] == game['answer']):
        raise ValueError('Inconsistent solved flag')
    if not solved and len(turns) != spec['budget']:
        raise ValueError('Unfinished official game')
    return dict(solved=solved, turns=[{k: t.get(k) for k in (
        'guess', 'feedback', 'candidates_after', 'seconds', 'selected_value', 'forced_opener')}
        for t in turns], search_seed=game['search_seed'])


def differences(games):
    traces = [games[n]['turns'] for n in NAMES]
    lengths = [len(games[n]['turns']) for n in NAMES if games[n]['solved']]
    diverging = 0
    candidate_gap = 0
    history_splits = 0
    # Only compare positions where all boards are still playing. Stopping early
    # is an outcome difference, not an invented subsequent decision.
    for index in range(1, min(map(len, traces))):
        if len({trace[index]['guess'] for trace in traces}) > 1:
            diverging += 1
        counts = [trace[index]['candidates_after'] for trace in traces]
        if all(isinstance(n, int) for n in counts):
            candidate_gap = max(candidate_gap, max(counts) - min(counts))
    # Find different decisions after identical observed histories. Decisions
    # after divergent histories are not presented as the same-state comparison.
    histories = defaultdict(list)
    for name, trace in zip(NAMES, traces):
        history = ()
        for index, move in enumerate(trace):
            if index:
                histories[history].append((name, move['guess']))
            history += ((move['guess'], tuple(move['feedback'])),)
    for decisions in histories.values():
        if len(decisions) >= 2 and len({guess for _, guess in decisions}) > 1:
            history_splits += 1
    wins = sum(g['solved'] for g in games.values())
    return dict(outcome_split=0 < wins < 3, wins=wins,
                winning_guess_gap=max(lengths) - min(lengths) if len(lengths) >= 2 else 0,
                diverging_rounds=diverging, same_history_splits=history_splits,
                second_guess_choices=len({t[1]['guess'] for t in traces}) if all(len(t) > 1 for t in traces) else 0,
                max_candidate_gap=candidate_gap)


def rank_key(row):
    m = row['metrics']
    # Lexicographic priorities, no arbitrary weighted composite score.
    return (-int(m['outcome_split']), -m['winning_guess_gap'], -m['diverging_rounds'],
            -m['same_history_splits'], -m['second_guess_choices'], -m['max_candidate_gap'],
            row['answer'], row['source'], row['condition'], row['repeat'], row['search_seed'])


def source_matches(source):
    checks = []
    for name in ('core.py', 'solvers.py'):
        saved = source / 'source' / name
        current = ROOT / 'wordle_solver' / name
        if not saved.exists():
            return None
        checks.append(saved.read_bytes() == current.read_bytes())
    return all(checks)


def compatibility(spec, search, seed, demo_words, args, same_code):
    reasons = []
    if demo_words is None:
        reasons.append('demo dictionary unavailable; exact dictionary match unknown')
    elif tuple(sorted(spec['words'])) != demo_words:
        reasons.append('dictionary differs from demo')
    for key, expected in (('depth', args.demo_depth), ('rollouts', args.demo_rollouts),
                          ('action_limit', args.demo_actions)):
        if search.get(key) != expected:
            reasons.append(f'{key}={search.get(key)!r}; demo={expected}')
    if seed != args.demo_seed:
        reasons.append(f'search seed={seed}; demo={args.demo_seed}')
    if same_code is not True:
        reasons.append('solver source differs' if same_code is False else 'saved solver source unavailable')
    return reasons


def scan(source, args, demo_words):
    manifest_path = source / 'manifest.json'
    manifest = read_json(manifest_path)
    search = manifest.get('search', manifest.get('settings', {}))
    selected = {name: spec for name, spec in manifest['conditions'].items()
                if spec['length'] == 5 and spec['size'] == args.size
                and spec['budget'] in args.budgets and spec.get('opener') == 'stare'}
    if not selected:
        return [], dict(source=str(source), selected_conditions=[], files_read=0,
                        incomplete_groups=0, errors=[], matched_groups=0)
    groups = defaultdict(dict)
    errors = []
    files_read = 0
    # Condition-prefixed glob avoids parsing unrelated lengths/dictionaries.
    for condition, spec in sorted(selected.items()):
        for path in sorted((source / 'games').glob(f'{condition}_A*_R*_*.json')):
            files_read += 1
            if files_read % 300 == 0:
                print(f'{source.name}: read {files_read} selected files', flush=True)
            try:
                game = read_json(path)
                name = game['solver']
                if name not in NAMES or game['condition'] != condition:
                    raise ValueError('Unexpected solver or condition')
                index = game['answer_index']
                if spec['answers'][index] != game['answer']:
                    raise ValueError('Answer does not match manifest schedule')
                key = (condition, index, game['answer'], game['repeat'], game['search_seed'])
                if name in groups[key]:
                    raise ValueError('Duplicate game identity')
                groups[key][name] = dict(compact_game(game, spec), file=str(path))
                del game
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                errors.append(f'{path}: {error}')
    rows = []
    incomplete = 0
    same_code = source_matches(source)
    for (condition, index, answer, repeat, seed), games in groups.items():
        if set(games) != set(NAMES):
            incomplete += 1
            continue
        spec = selected[condition]
        reasons = compatibility(spec, search, seed, demo_words, args, same_code)
        row = dict(source=str(source), condition=condition, answer=answer,
                   answer_index=index, repeat=repeat, search_seed=seed, budget=spec['budget'],
                   metrics=differences(games), games=games, demo_mismatches=reasons,
                   needs_backend_replay=True, entropy_reused=manifest.get('entropy_reused', False),
                   search={k: search.get(k) for k in ('depth', 'rollouts', 'action_limit')})
        rows.append(row)
    return rows, dict(source=str(source), selected_conditions=list(selected),
        files_read=files_read, incomplete_groups=incomplete, errors=errors,
        matched_groups=len(rows), solver_source_matches=same_code,
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())


def write_reports(output, rows, sources, args):
    output.mkdir(parents=True, exist_ok=True)
    report = dict(policy='Read-only saved traces; no solver calls; official turns only.',
        ranking_priorities=['outcome split', 'winning guess gap', 'diverging common rounds',
                            'same-history decision splits', 'second-guess choices', 'candidate gap'],
        demo_reference=dict(depth=args.demo_depth, rollouts=args.demo_rollouts,
                            action_limit=args.demo_actions, seed=args.demo_seed,
                            dictionary=str(args.demo_dictionary), opener='stare'),
        sources=sources, candidates=rows)
    (output / 'candidates.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    fields = ['budget', 'rank', 'answer', 'source', 'condition', 'repeat', 'search_seed',
              'outcome_split', 'winning_guess_gap', 'diverging_rounds', 'same_history_splits',
              'second_guess_choices', 'max_candidate_gap', 'demo_mismatches']
    for name in NAMES:
        fields.extend(f'{name}_{suffix}' for suffix in ('result', 'sequence', 'candidates', 'planning_seconds'))
    with (output / 'candidates.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            flat = {k: row[k] for k in ('budget', 'rank', 'answer', 'source', 'condition', 'repeat', 'search_seed')}
            flat.update({k: v for k, v in row['metrics'].items() if k in fields})
            flat['demo_mismatches'] = '; '.join(row['demo_mismatches']) or 'Reference settings/source match; replay still required'
            for name in NAMES:
                game = row['games'][name]
                flat[f'{name}_result'] = f"WIN {len(game['turns'])}" if game['solved'] else f"FAIL {len(game['turns'])}"
                flat[f'{name}_sequence'] = ' '.join(t['guess'].upper() for t in game['turns'])
                flat[f'{name}_candidates'] = ' '.join(str(t['candidates_after']) for t in game['turns'])
                flat[f'{name}_planning_seconds'] = sum(t['seconds'] or 0 for t in game['turns'])
            writer.writerow(flat)
    lines = [
        'SAVED WORDLE DEMO CANDIDATES',
        'No solvers run. Recovery ignored. Missing three-way matches excluded.',
        'Budgets are evaluated as saved; win-planner traces are never truncated to invent another budget.',
        'Top examples are selected demonstrations, not evidence of general superiority.',
        'All examples need backend replay before presentation. Timing reflects original run conditions.',
        'Second-turn choices share a state after STARE; later guesses may use different histories.',
        '',
    ]
    for budget in sorted(set(args.budgets)):
        candidates = [r for r in rows if r['budget'] == budget]
        lines.append(f'BUDGET {budget}: {len(candidates)} complete matched examples')
        for row in (r for r in candidates if r['rank'] <= args.top):
            metrics = row['metrics']
            lines.append(f"  #{row['rank']} {row['answer'].upper()} | outcome split={metrics['outcome_split']} | "
                         f"winning gap={metrics['winning_guess_gap']} | different common rounds={metrics['diverging_rounds']}")
            lines.append(f"    {row['source']} / {row['condition']} / repeat {row['repeat']} / seed {row['search_seed']}")
            for name in NAMES:
                game = row['games'][name]
                sequence = ' '.join(t['guess'].upper() for t in game['turns'])
                seconds = sum(t['seconds'] or 0 for t in game['turns'])
                result = 'WIN' if game['solved'] else 'FAIL'
                lines.append(f"    {name:7} {result:4} {len(game['turns'])} | {sequence} | {seconds:.3f}s planning")
            lines.append('    Demo checks: ' + ('; '.join(row['demo_mismatches']) or 'reference settings/source match; replay required'))
        if not candidates:
            lines.append('  No complete matched records for this budget in the selected sources.')
        lines.append('')
    for source in sources:
        lines.append(f"Source {source['source']}: {source['matched_groups']} matched, "
                     f"{source['incomplete_groups']} incomplete, {len(source['errors'])} file errors")
        lines.extend('  ' + error for error in source['errors'][:10])
    (output / 'shortlist.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, nargs='+', required=True, help='Run directories containing manifest.json and games/')
    parser.add_argument('--output', type=Path, required=True, help='New/empty directory outside the source runs')
    parser.add_argument('--budgets', type=int, nargs='+', default=[3, 4, 6])
    parser.add_argument('--size', type=int, default=2315)
    parser.add_argument('--top', type=int, default=10, help='Top positions per budget, including boundary ties; CSV/JSON include all matches')
    parser.add_argument('--demo-dictionary', type=Path, default=DEFAULT_DICTIONARY)
    parser.add_argument('--demo-depth', type=int, default=1)
    parser.add_argument('--demo-rollouts', type=int, default=10)
    parser.add_argument('--demo-actions', type=int, default=100)
    parser.add_argument('--demo-seed', type=int, default=0)
    args = parser.parse_args()
    sources = list(dict.fromkeys(p.resolve() for p in args.source))
    output = args.output.resolve()
    if args.top < 1 or args.size < 1 or any(b < 1 for b in args.budgets):
        parser.error('top, size and budgets must be positive')
    for source in sources:
        if not (source / 'manifest.json').is_file() or not (source / 'games').is_dir():
            parser.error(f'{source} must contain manifest.json and games/')
        if output == source or source in output.parents or output in source.parents:
            parser.error('Output must be separate from every input run directory')
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error('Output must be a new or empty directory; existing reports are not overwritten')
    demo_words = None
    if args.demo_dictionary.exists():
        demo_words = tuple(sorted({w.strip().lower() for w in args.demo_dictionary.read_text(encoding='utf-8-sig').splitlines()
                                   if len(w.strip()) == 5 and w.strip().isascii() and w.strip().isalpha()}))
    rows, summaries = [], []
    try:
        for source in sources:
            print(f'Reading saved results in {source}; no solver computation.', flush=True)
            found, summary = scan(source, args, demo_words)
            rows.extend(found)
            summaries.append(summary)
        ordered = []
        for budget in sorted(set(args.budgets)):
            previous_score, rank = None, 0
            for position, row in enumerate(sorted((r for r in rows if r['budget'] == budget), key=rank_key), 1):
                score = rank_key(row)[:6]
                if score != previous_score:
                    rank = position
                    previous_score = score
                row['rank'] = rank
                ordered.append(row)
        write_reports(output, ordered, summaries, args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f'Cannot produce report: {error}\n')
    print(f"Wrote {len(ordered)} matched examples to {output}")
    print(f"Read {output / 'shortlist.txt'} first; CSV and JSON include all ranked examples.")
    print('Saved search seeds often differ from the website seed. Replay before presentation.')


if __name__ == '__main__':
    main()
