"""Run fixed-seed demo games and find explainable planner disagreements."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path


def demo_task(task):
    answer, words, settings, solver, destination = task
    from .batch import atomic_json, play
    from .core import feedback
    from .solvers import SearchConfig
    feedback.cache_clear()
    game = play(solver, words, answer, 6, SearchConfig(**settings), 'stare', False)
    game.update(condition='L5_N2315_B6', solver=solver, answer=answer,
                repeat=0, search_seed=settings['seed'])
    atomic_json(Path(destination), game)
    return f'{answer.upper()} {solver}: {"solved" if game["solved"] else "failed"}, {len(game["turns"])} guesses'


def prepare_demo(args, parser):
    from server.engine import PRESETS
    from .batch import atomic_json
    from .core import load_dictionary
    words = load_dictionary(args.dictionary, 5, None, 0)
    if len(words) != 2315 or 'stare' not in words:
        parser.error('Use the demo dictionary: 2,315 original answers including STARE')
    settings = dict(PRESETS['demo-100'])
    settings['seed'] = args.seed
    answers = tuple(w.lower() for w in args.words) if args.words else words
    if len(set(answers)) != len(answers) or not set(answers) <= set(words):
        parser.error('--words must be distinct words in the demo dictionary')
    folder = args.output/'demo_games'
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name('core.py'),
                 Path(__file__).with_name('solvers.py'), Path(__file__).with_name('batch.py'),
                 Path(__file__).resolve().parents[1]/'server'/'engine.py'):
        digest.update(path.read_bytes())
    manifest = dict(words=words, answers=answers, settings=settings, budget=6,
                    opener='stare', opponent=args.opponent, code_sha256=digest.hexdigest())
    # Normalize tuples before checking the saved JSON for safe resume.
    manifest = json.loads(json.dumps(manifest))
    target = folder/'manifest.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8')) != manifest:
        parser.error('Demo settings, word selection or code changed; use a new --output directory')
    atomic_json(target, manifest)
    games = folder/'games'
    games.mkdir(exist_ok=True)
    tasks = [(answer, words, settings, solver, str(games/f'L5_N2315_B6_A{index}_R0_{solver}.json'))
             for index,answer in enumerate(answers) for solver in ('information',args.opponent)
             if not (games/f'L5_N2315_B6_A{index}_R0_{solver}.json').exists()]
    print(f'Demo settings: {settings}; budget 6; STARE. {len(tasks)} games pending; '
          'completed games will be skipped.', flush=True)
    if args.workers == 1:
        for index,result in enumerate(map(demo_task,tasks),1):
            print(f'[{index}/{len(tasks)}] {result}',flush=True)
    else:
        with mp.get_context('spawn').Pool(args.workers) as pool:
            for index,result in enumerate(pool.imap_unordered(demo_task,tasks,chunksize=1),1):
                print(f'[{index}/{len(tasks)}] {result}',flush=True)
    return folder


def path_text(game):
    return ' → '.join(turn['guess'].upper() for turn in game['turns'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, default=Path('output/followup_100'))
    parser.add_argument('--information', type=Path, default=Path('output/planned_information_v2/followup_100'))
    parser.add_argument('--opponent', choices=['win', 'guesses'], default='win')
    parser.add_argument('--output', type=Path, help='Default: separate folder for selected seed and opponent')
    parser.add_argument('--seed', type=int, default=879, help='Same search seed for every word (default: 879)')
    parser.add_argument('--saved-only', action='store_true', help='Only inspect saved games matching budget 6 and --seed')
    parser.add_argument('--dictionary', type=Path, default=Path('wordle_resources/wordle_repo/math/data/shared/words/mystery.txt'))
    parser.add_argument('--words', nargs='+', help='Optional small selection; default tests all 2,315 demo answers')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--top', type=int, default=25)
    args = parser.parse_args()
    if args.output is None:
        args.output = Path(f'output/personality_demo_seed{args.seed}_100_{args.opponent}')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if not args.saved_only:
        args.base = args.information = prepare_demo(args, parser)
    files = sorted((args.information/'games').glob('*_information.json'))
    if not files:
        parser.error(f'No information game records in {args.information}/games')
    results = []
    matched = 0
    for index, file in enumerate(files, 1):
        other_path = args.base/'games'/file.name.replace('_information.json', f'_{args.opponent}.json')
        if not other_path.exists():
            continue
        info = json.loads(file.read_text(encoding='utf-8'))
        other = json.loads(other_path.read_text(encoding='utf-8'))
        if not info['condition'].endswith('_B6') or any(g.get('search_seed') != args.seed for g in (info, other)):
            continue
        if any(info.get(key) != other.get(key) for key in ('condition', 'answer', 'repeat')):
            raise ValueError(f'Mismatched games: {file} and {other_path}')
        matched += 1
        # Histories are identical until this first disagreement. Later paths cannot
        # establish that different guesses came from the same knowledge state.
        for turn_index, (a, b) in enumerate(zip(info['turns'], other['turns']), 1):
            if a['guess'] == b['guess']:
                if a['feedback'] != b['feedback']:
                    raise ValueError(f'Inconsistent feedback: {file}')
                continue
            ga, gb = a['guess'], b['guess']
            va, vb = a.get('root_values', {}), b.get('root_values', {})
            comparable = all(g in va and g in vb for g in (ga, gb))
            info_gap = va[ga]-va[gb] if comparable else None
            other_gap = vb[gb]-vb[ga] if comparable else None
            strict = comparable and info_gap > 1e-9 and other_gap > 1e-9
            results.append(dict(condition=info['condition'], answer=info['answer'].upper(),
                turn=turn_index, candidates=a['candidates_before'],
                information_guess=ga.upper(), other_guess=gb.upper(),
                strict_opposing_preferences=strict, both_guesses_evaluated=comparable,
                information_score_own=va.get(ga), information_score_other=va.get(gb),
                other_score_own=vb.get(gb), other_score_information=vb.get(ga),
                information_preference_gap=info_gap, other_preference_gap=other_gap,
                information_solved=info['solved'], other_solved=other['solved'],
                different_outcome=info['solved'] != other['solved'],
                information_turns=len(info['turns']), other_turns=len(other['turns']),
                information_path=path_text(info), other_path=path_text(other)))
            break
        if index % 1000 == 0:
            print(f'Read {index}/{len(files)} information games', flush=True)
    results.sort(key=lambda r: (not r['strict_opposing_preferences'], not r['different_outcome'],
                               -abs(r['information_turns']-r['other_turns']), r['condition'], r['answer']))
    args.output.mkdir(parents=True, exist_ok=True)
    if results:
        with (args.output/'examples.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    report = ['# Planner personality examples',
        f'Compared information v2 against {args.opponent}: {matched} matched games; {len(results)} first disagreements. Budget 6; search seed {args.seed} for every game.',
        'Ranked first by strict opposing preferences on the same two guesses, then different win/loss outcomes, then turn-count difference.',
        'Scores are sampled estimates in different units. A different eventual outcome illustrates a case; it does not prove one decision was safer.',
        'Information v2 scores information plus completion. Win scores probability within budget; guesses scores negative expected guess cost.',
        'Replay with the same dictionary, budget, opener and search settings. Sampling differences in the live app may change the path.']
    for r in results[:args.top]:
        report += [f'\n## {r["answer"]} — {r["condition"]}',
            f'Turn {r["turn"]}, {r["candidates"]} candidates: information chose {r["information_guess"]}; {args.opponent} chose {r["other_guess"]}.',
            f'Strict opposing preferences: {r["strict_opposing_preferences"]}; both evaluated both guesses: {r["both_guesses_evaluated"]}.',
            f'Information: {r["information_path"]} — {"solved" if r["information_solved"] else "failed"}.',
            f'{args.opponent}: {r["other_path"]} — {"solved" if r["other_solved"] else "failed"}.',
            f'Information scores (own / other): {r["information_score_own"]} / {r["information_score_other"]}.',
            f'{args.opponent} scores (own / information): {r["other_score_own"]} / {r["other_score_information"]}.']
    (args.output/'examples.md').write_text('\n\n'.join(report), encoding='utf-8')
    print(f'Saved {args.output}; {matched} matched games, {len(results)} disagreements, '
          f'{sum(r["strict_opposing_preferences"] for r in results)} strict opposing preferences.', flush=True)


if __name__ == '__main__':
    main()
