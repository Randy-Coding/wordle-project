"""Compare saved outcomes by ambiguity after the shared opening; no solvers."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


BANDS = ('1-10', '11-50', '51-100', '101+')
STRATEGIES = ('entropy', 'guesses', 'win')


def band_for(count):
    if count < 1:
        raise ValueError('Candidate count must be positive')
    return '1-10' if count <= 10 else '11-50' if count <= 50 else '51-100' if count <= 100 else '101+'


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=Path('output/followup_100'))
    parser.add_argument('--output', type=Path, default=Path('output/difficulty'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.input / 'manifest.json').read_text(encoding='utf-8'))
    matched = defaultdict(dict)
    issues = []
    files = sorted((args.input / 'games').glob('*.json'))
    for index, path in enumerate(files):
        game = json.loads(path.read_text(encoding='utf-8'))
        if game['solver'] not in STRATEGIES:
            continue
        turns = game['turns']
        if not turns or not turns[0].get('forced_opener'):
            issues.append(dict(file=path.name, issue='Missing shared fixed opener'))
            continue
        key = (game['condition'], game['answer'], game.get('repeat', 0))
        strategy = game['solver']
        if strategy in matched[key]:
            issues.append(dict(file=path.name, issue='Duplicate strategy for matched answer'))
            continue
        matched[key][strategy] = dict(file=path.name, solved=bool(game['solved']),
            guesses=len(turns), candidates=turns[0]['candidates_after'],
            opener=turns[0]['guess'], feedback=tuple(turns[0]['feedback']),
            seconds=sum(t['seconds'] for t in turns),
            timing_origin=game.get('timing_origin', 'current_run'),
            recovery_total=game.get('total_guesses_until_solved'))
        if (index+1) % 1000 == 0:
            print(f'Read {index+1}/{len(files)} files', flush=True)

    buckets = defaultdict(list)
    answer_rows = []
    for (condition, answer, repeat), games in sorted(matched.items()):
        if set(games) != set(STRATEGIES):
            issues.append(dict(file=str((condition, answer, repeat)), issue='Incomplete matched trio; excluded'))
            continue
        if len({(g['opener'], g['feedback'], g['candidates']) for g in games.values()}) != 1:
            issues.append(dict(file=str((condition, answer, repeat)), issue='Opening states disagree; excluded'))
            continue
        count = games['entropy']['candidates']
        band = band_for(count)
        buckets[(condition, band)].append((answer, repeat, games))
        row = dict(condition=condition, answer=answer, repeat=repeat,
                   candidates_after_opener=count, difficulty_band=band)
        for name in STRATEGIES:
            row.update({f'{name}_solved': games[name]['solved'],
                        f'{name}_guesses': games[name]['guesses'],
                        f'{name}_planning_seconds': games[name]['seconds']})
        answer_rows.append(row)

    summary = []
    pairs = []
    for (condition, band), entries in sorted(buckets.items(), key=lambda item: (item[0][0], BANDS.index(item[0][1]))):
        spec = manifest['conditions'][condition]
        for name in STRATEGIES:
            games = [g[name] for _, _, g in entries]
            wins = [g for g in games if g['solved']]
            counts = Counter(g['guesses'] for g in wins)
            row = dict(condition=condition, size=spec['size'], budget=spec['budget'],
                difficulty_band=band, strategy=name, games=len(games),
                distinct_answers=len({a for a, _, _ in entries}),
                solved=len(wins), failed=len(games)-len(wins), solve_rate=len(wins)/len(games),
                mean_guesses_wins=mean(g['guesses'] for g in wins) if wins else '',
                min_guesses_wins=min((g['guesses'] for g in wins), default=''),
                max_guesses_wins=max((g['guesses'] for g in wins), default=''),
                mean_turns_all=mean(g['guesses'] for g in games),
                mean_planning_seconds=mean(g['seconds'] for g in games),
                median_planning_seconds=median(g['seconds'] for g in games),
                timing_origins=';'.join(sorted({g['timing_origin'] for g in games})),
                successful_guess_histogram=json.dumps(dict(sorted(counts.items()))))
            for turn in range(1, spec['budget']+1):
                row[f'solved_by_{turn}'] = sum(n for k,n in counts.items() if k <= turn)/len(games)
            summary.append(row)
        for left, right in (('guesses', 'win'), ('entropy', 'guesses'), ('entropy', 'win')):
            games = [(g[left], g[right]) for _, _, g in entries]
            both = [(a,b) for a,b in games if a['solved'] and b['solved']]
            left_only = [answer for answer, _, g in entries if g[left]['solved'] and not g[right]['solved']]
            right_only = [answer for answer, _, g in entries if g[right]['solved'] and not g[left]['solved']]
            pairs.append(dict(condition=condition, difficulty_band=band, left=left, right=right,
                pairs=len(games), both_win=len(both),
                both_fail=sum(not a['solved'] and not b['solved'] for a,b in games),
                left_only_win=len(left_only), right_only_win=len(right_only),
                right_minus_left_solve_rate=(len(right_only)-len(left_only))/len(games),
                mean_right_minus_left_guesses_both_win=mean(b['guesses']-a['guesses'] for a,b in both) if both else '',
                left_only_words=' '.join(left_only), right_only_words=' '.join(right_only)))
    write_csv(args.output/'by_difficulty.csv', summary)
    write_csv(args.output/'paired_outcomes.csv', pairs)
    answer_rows.sort(key=lambda row: (row['condition'], -row['candidates_after_opener'], row['answer']))
    write_csv(args.output/'words.csv', answer_rows)
    notes = dict(files_read=len(files), matched_answer_trios=sum(len(v) for v in buckets.values()),
        issues=issues, definition='Difficulty is ambiguity after the shared fixed opener, not universal word difficulty.',
        cautions=['No solver executions. Only saved official outcomes are compared.',
                  'Bands may have unequal counts; always report denominators.',
                  'Words sharing opening feedback share a starting state; they are not distinct difficulty states.',
                  'Candidate count ignores how hard the words are to distinguish in subsequent guesses.',
                  'Entropy timings are reused from the original run; planner timings are from the follow-up.',
                  'Successful-only averages compare different subsets; paired both-win differences are also provided.',
                  'This is exploratory subgroup analysis after viewing aggregate results, not a prespecified confirmatory test.'])
    (args.output/'notes.json').write_text(json.dumps(notes, indent=2), encoding='utf-8')
    print(f'\nSaved {args.output}; {notes["matched_answer_trios"]} matched answer trios; {len(issues)} issues.', flush=True)
    print('Read by_difficulty.csv for metrics, paired_outcomes.csv for matched wins, words.csv for examples.')


if __name__ == '__main__':
    main()
