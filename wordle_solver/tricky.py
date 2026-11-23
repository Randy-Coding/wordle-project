"""Targeted tests of the user's selected tricky words; no difficulty ranking."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from time import perf_counter

from . import batch
from .__main__ import positive
from .core import load_dictionary


WORD_GROUPS = {
    'high_failure_tricky': 'PIQUE SWILL NYMPH VIVID CAULK FOYER KNOLL TRYST FJORD SIEGE CYNIC EPOXY GAWKY',
    'preply_2025_supplied': 'INBOX EDIFY KEFIR KNELL LORIS QUOTA HAZEL IDIOM IMBUE GIZMO',
    'dictionary_com_2022_supplied': 'TRICE KNOLL SMITE TACIT ATOLL PINEY TROPE SWILL FLOUT INTER DROLL PINTO EPOXY NATAL RUDER COYLY TRYST SPIEL HOMER RUPEE GAWKY PIETY PRIMO TROVE CACAO',
}


def export_words(output):
    rows = []
    for path in sorted((output/'games').glob('*.json')):
        game = json.loads(path.read_text(encoding='utf-8'))
        turns = game['turns']
        rows.append(dict(condition=game['condition'], answer=game['answer'], solver=game['solver'],
                         solved=game['solved'], guesses_used=len(turns),
                         total_guesses_with_recovery=game.get('total_guesses_until_solved'),
                         planning_seconds=sum(t['seconds'] for t in turns),
                         sequence=' -> '.join(t['guess'].upper() for t in turns),
                         groups=';'.join(k for k,v in WORD_GROUPS.items() if game['answer'].upper() in v.split())))
    if rows:
        with (output/'per_word.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary', type=Path, default=Path('wordle_resources/wordle_repo/math/data/shared/words/guess.txt'))
    parser.add_argument('--budgets', nargs='+', type=positive, default=[3, 4, 6])
    parser.add_argument('--workers', type=positive, default=6)
    parser.add_argument('--rollouts', type=positive, default=100)
    parser.add_argument('--depth', type=positive, default=1)
    parser.add_argument('--action-limit', type=positive, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--recovery', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('output/tricky_words'))
    args = parser.parse_args()
    words = load_dictionary(args.dictionary, 5, None, args.seed)
    answers = sorted({w.lower() for group in WORD_GROUPS.values() for w in group.split()})
    missing = sorted(set(answers)-set(words))
    if missing:
        parser.error('Selected words missing from dictionary: ' + ', '.join(missing)
                     + '. Use the full legal dictionary; words will not be silently omitted.')
    if 'stare' not in words:
        parser.error('STARE must be legal')
    specs = {f'L5_N{len(words)}_B{budget}': dict(length=5, size=len(words), budget=budget,
              words=words, answers=answers, opener='stare') for budget in sorted(set(args.budgets))}
    settings = dict(seed=args.seed, depth=args.depth, rollouts=args.rollouts,
                    action_limit=args.action_limit, recovery=args.recovery, workers=args.workers)
    digest = hashlib.sha256()
    for name in ('core.py', 'solvers.py', 'batch.py', 'tricky.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    manifest = json.loads(json.dumps(dict(schema_version=2, settings=settings, conditions=specs,
        code_sha256=digest.hexdigest(), supplied_groups=WORD_GROUPS,
        dictionary_sha256=hashlib.sha256(args.dictionary.read_bytes()).hexdigest(),
        interpretation='User-selected human-tricky examples, not a representative random sample.')))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/'manifest.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != manifest:
            parser.error('Configuration or code differs; choose another output directory')
    else:
        if any(args.output.iterdir()):
            parser.error('Output directory must be empty or have a matching manifest')
        batch.atomic_json(path, manifest)
    game_dir = args.output/'games'
    game_dir.mkdir(exist_ok=True)
    tasks = [(condition, index, 0, name, str(game_dir/f'{condition}_A{index}_R0_{name}.json'))
             for condition in specs for index in range(len(answers)) for name in ('entropy', 'guesses', 'win')
             if not (game_dir/f'{condition}_A{index}_R0_{name}.json').exists()]
    total = len(specs)*len(answers)*3
    done = total-len(tasks)
    print(f'{len(answers)} unique words; {total} games; {done} saved; {len(tasks)} pending.', flush=True)
    print('All three strategies are run; entropy is not reused from the earlier random sample.', flush=True)
    pool = None
    started = perf_counter()
    try:
        if args.workers == 1:
            batch._worker_specs, batch._worker_settings = specs, settings
            results = map(batch.run_task, tasks)
        elif tasks:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=batch.initialize_worker,
                                               initargs=(specs, settings))
            results = pool.imap_unordered(batch.run_task, tasks, chunksize=1)
        else:
            results = iter(())
        for result in results:
            done += 1
            print(f'[{done}/{total}] {result["condition"]} {result["answer"].upper()} '
                  f'{result["solver"]}: {"win" if result["solved"] else "fail"}, '
                  f'{result["turns"]} guesses, {result["seconds"]:.2f}s planning', flush=True)
        if pool:
            pool.close()
            pool.join()
            pool = None
    except KeyboardInterrupt:
        print('Stopped. Repeat the same command to resume.', flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
        batch.summarize(args.output)
        export_words(args.output)
        print(f'Elapsed: {perf_counter()-started:.1f}s. Per-word comparison: {args.output / "per_word.csv"}', flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
