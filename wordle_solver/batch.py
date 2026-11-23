"""Resumable, one-factor-at-a-time experiments. Execute manually."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import os
import multiprocessing as mp
import signal
from datetime import datetime, timezone
from collections import Counter, defaultdict
from dataclasses import asdict
from math import log2, isclose
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

from .__main__ import positive
from .core import State, feedback, load_dictionary, partition
from .solvers import Decision, EntropySolver, ExpectimaxSolver, SearchConfig


_worker_specs = None
_worker_settings = None


def initialize_worker(specs, settings):
    global _worker_specs, _worker_settings
    _worker_specs, _worker_settings = specs, settings
    # Parent handles Ctrl+C and stops the pool cleanly.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def run_task(task):
    """One reproducible game. Write locally; avoid shipping large traces over IPC."""
    condition, index, repeat, name, path = task
    spec = _worker_specs[condition]
    settings = _worker_settings
    answer = spec['answers'][index]
    search_seed = settings['seed'] + 1000003 * repeat + index
    feedback.cache_clear()
    result = play(name, tuple(spec['words']), answer, spec['budget'],
                  SearchConfig(settings['depth'], settings['rollouts'], settings['action_limit'], search_seed),
                  spec['opener'], settings['recovery'])
    result.update(condition=condition, solver=name, answer=answer,
                  answer_index=index, repeat=repeat, search_seed=search_seed)
    atomic_json(Path(path), result)
    return dict(condition=condition, solver=name, answer=answer, solved=result['solved'],
                turns=len(result['turns']), seconds=sum(t['seconds'] for t in result['turns']))


def atomic_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def play(name, words, answer, budget, config, opener=None, recovery=False):
    game_started = perf_counter()
    if opener is not None and opener not in words:
        raise ValueError('Fixed opener must be a legal dictionary word')
    solver = EntropySolver() if name == 'entropy' else ExpectimaxSolver(name, config)
    state = State(words, budget)
    turns = []
    while state.remaining:
        forced = not turns and opener is not None
        decision = Decision(opener, {}, 0.0) if forced else solver.choose(state, words)
        pattern = feedback(decision.guess, answer)
        previous_candidates = state.candidates
        before = len(state.candidates)
        state = state.observe(decision.guess, pattern)
        measurement_started = perf_counter()
        groups = partition(previous_candidates, decision.guess)
        expected_information = -sum((len(g)/before)*log2(len(g)/before) for g in groups.values())
        measurement_seconds = perf_counter() - measurement_started
        turns.append(dict(guess=decision.guess, feedback=pattern,
                          candidates_before=before, candidates_after=len(state.candidates),
                          seconds=decision.seconds, information_bits=log2(before / len(state.candidates)),
                          selected_value=decision.values.get(decision.guess), forced_opener=forced,
                          root_values=decision.values, diagnostics=decision.diagnostics,
                          expected_information_bits=expected_information,
                          feedback_group_sizes=[len(g) for g in groups.values()],
                          measurement_seconds=measurement_seconds,
                          tied_best_count=sum(isclose(v, max(decision.values.values()), abs_tol=1e-12, rel_tol=0)
                                              for v in decision.values.values()) if decision.values else None,
                          leaf_rollouts=decision.leaf_rollouts,
                          action_evaluations=decision.action_evaluations))
        if decision.guess == answer:
            break
    official_elapsed = perf_counter() - game_started
    official_candidates = state.candidates
    solved = turns[-1]['guess'] == answer
    recovery_turns = []
    if recovery and not solved:
        # Separate stream: diagnostics cannot alter official-game randomness.
        recovery_config = SearchConfig(config.depth, config.rollouts, config.action_limit,
                                       config.seed + 2000000011)
        recovery_solver = EntropySolver() if name == 'entropy' else ExpectimaxSolver(name, recovery_config)
        while True:
            # Grant one additional guess after each failure. The win objective
            # remains success within the newly available one-guess horizon.
            state = State(state.candidates, 1)
            decision = recovery_solver.choose(state, words)
            pattern = feedback(decision.guess, answer)
            before = len(state.candidates)
            state = state.observe(decision.guess, pattern)
            recovery_turns.append(dict(guess=decision.guess, feedback=pattern,
                                       candidates_before=before, candidates_after=len(state.candidates),
                                       seconds=decision.seconds,
                                       information_bits=log2(before / len(state.candidates)),
                                       selected_value=decision.values[decision.guess],
                                       leaf_rollouts=decision.leaf_rollouts,
                                       action_evaluations=decision.action_evaluations,
                                       root_values=decision.values, diagnostics=decision.diagnostics,
                                       extended_budget=budget + len(recovery_turns) + 1))
            if decision.guess == answer:
                break
    return dict(solved=solved, turns=turns, recovery_turns=recovery_turns,
                official_elapsed_seconds=official_elapsed,
                elapsed_seconds=perf_counter()-game_started,
                official_ending_candidates=official_candidates,
                recovery_policy='one_extra_guess_at_a_time' if recovery else None,
                recovery_seed=config.seed + 2000000011 if recovery else None,
                total_guesses_until_solved=(len(turns) + len(recovery_turns))
                if solved or recovery_turns else None)


def summarize(directory):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    groups = defaultdict(list)
    for path in sorted((directory / 'games').glob('*.json')):
        game = json.loads(path.read_text(encoding='utf-8'))
        # Summaries need metrics, not the potentially large search traces.
        for turn in game['turns'] + game.get('recovery_turns', []):
            turn.pop('diagnostics', None)
            turn.pop('root_values', None)
        groups[(game['condition'], game['solver'])].append(game)
    rows = []
    for (condition, solver), games in sorted(groups.items()):
        spec = manifest['conditions'][condition]
        wins = [g for g in games if g['solved']]
        turns = [t for g in games for t in g['turns']]
        histogram = Counter(len(g['turns']) for g in wins)
        row = dict(condition=condition, length=spec['length'], size=spec['size'],
                   budget=spec['budget'], solver=solver, games=len(games),
                   distinct_answers=len({g['answer'] for g in games}),
                   solved=len(wins), failed=len(games) - len(wins), solve_rate=len(wins) / len(games),
                   mean_guesses_wins=mean(len(g['turns']) for g in wins) if wins else '',
                   mean_turns_all=mean(len(g['turns']) for g in games),
                   total_planning_seconds=sum(t['seconds'] for t in turns),
                   mean_decision_seconds=mean(t['seconds'] for t in turns),
                   mean_information_bits_per_turn=mean(t['information_bits'] for t in turns),
                   successful_guess_counts=json.dumps(dict(sorted(histogram.items()))))
        completed_recovery = [g for g in games if g.get('total_guesses_until_solved') is not None]
        row['mean_guesses_including_recovery'] = (mean(g['total_guesses_until_solved'] for g in completed_recovery)
                                                if len(completed_recovery) == len(games) else '')
        row['recovery_planning_seconds'] = sum(t['seconds'] for g in games for t in g.get('recovery_turns', []))
        row['total_official_elapsed_seconds'] = (sum(g.get('official_elapsed_seconds', 0) for g in games)
                                                  if all(g.get('official_elapsed_seconds') is not None for g in games) else '')
        row['timing_origin'] = 'original_run_reused' if any('reused_from_condition' in g for g in games) else 'current_run'
        row['measurement_seconds'] = sum(t.get('measurement_seconds', 0) for t in turns)
        row['mean_expected_information_bits'] = mean(t['expected_information_bits'] for t in turns) if all('expected_information_bits' in t for t in turns) else ''
        for guess in range(1, max(s['budget'] for s in manifest['conditions'].values()) + 1):
            row[f'solved_by_{guess}'] = (sum(n for k, n in histogram.items() if k <= guess) / len(games)
                                        if guess <= spec['budget'] else '')
        rows.append(row)
    if rows:
        temporary = directory / 'summary.tmp'
        with temporary.open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(directory / 'summary.csv')
    print(f'Summary: {directory / "summary.csv"} ({len(rows)} groups)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output/pilot'))
    parser.add_argument('--workers', type=positive, default=1, help='Independent game processes; use 6 on the homelab')
    parser.add_argument('--summary-only', action='store_true')
    parser.add_argument('--dictionary-template', default='wordle_resources/wordle_repo/math/data/shared/words/hello/len{length}/mystery.txt')
    parser.add_argument('--length', type=positive, default=5)
    parser.add_argument('--size', type=positive, default=100)
    parser.add_argument('--budget', type=positive, default=6)
    parser.add_argument('--lengths', type=positive, nargs='+', default=[])
    parser.add_argument('--sizes', type=positive, nargs='+', default=[])
    parser.add_argument('--budgets', type=positive, nargs='+', default=[])
    parser.add_argument('--games', type=positive, default=10, help='Distinct answers per condition, capped at dictionary size')
    parser.add_argument('--repeats', type=positive, default=1, help='Independent planner seeds per answer')
    parser.add_argument('--depth', type=positive, default=1)
    parser.add_argument('--rollouts', type=positive, default=10)
    parser.add_argument('--action-limit', type=positive, default=100)
    parser.add_argument('--plan', type=Path, help='JSON with explicit conditions; see experiment_plan.example.json')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--opener', default='stare', help='Fixed legal opener; auto lets solvers choose')
    parser.add_argument('--recovery', action='store_true', help='Continue failures with one extra guess at a time; official losses stay losses')
    args = parser.parse_args()
    if args.summary_only:
        summarize(args.output)
        return
    conditions = sorted({(args.length, args.size, args.budget)}
                        | {(args.length, size, args.budget) for size in args.sizes}
                        | {(length, args.size, args.budget) for length in args.lengths}
                        | {(args.length, args.size, budget) for budget in args.budgets})
    settings = vars(args).copy()
    settings['plan'] = str(args.plan.resolve()) if args.plan else None
    settings['output'] = str(args.output.resolve())
    config = SearchConfig(args.depth, args.rollouts, args.action_limit, args.seed)
    specs = {}
    try:
        entries = (json.loads(args.plan.read_text(encoding='utf-8'))['conditions'] if args.plan else
                   [dict(length=l, size=s, budget=b, dictionary=args.dictionary_template.format(length=l), opener=args.opener)
                    for l, s, b in conditions])
        for entry in entries:
            length, size, budget = entry['length'], entry['size'], entry['budget']
            if not all(isinstance(x, int) and x > 0 for x in (length, size, budget)):
                raise ValueError('Length, size, and budget must be positive integers')
            source = Path(entry['dictionary'])
            full = load_dictionary(source, length, None, args.seed)
            base = load_dictionary(Path(entry['base_dictionary']), length, None, args.seed) if entry.get('base_dictionary') else ()
            if not set(base) <= set(full) or len(base) > size:
                raise ValueError('Base dictionary must fit size and be contained in source')
            opener_text = entry.get('opener', args.opener).lower()
            opener = None if opener_text == 'auto' else opener_text
            required = set(base) | ({opener} if opener else set())
            if not required <= set(full) or size > len(full) or len(required) > size:
                raise ValueError('Dictionary size or required opener is invalid')
            extras = sorted(set(full)-required)
            Random(args.seed).shuffle(extras)
            words = tuple(sorted(required | set(extras[:size-len(required)])))
            if opener is not None and opener not in words:
                raise ValueError(f'Opener {opener!r} is not in the {length}-letter, {size}-word dictionary. '
                                 'Choose a legal opener or use --opener auto.')
            answers = list(words)
            Random(args.seed + 1).shuffle(answers)
            key = f'L{length}_N{size}_B{budget}'
            if key in specs:
                raise ValueError(f'Duplicate condition {key}')
            specs[key] = dict(length=length, size=size, budget=budget, words=words,
                              answers=answers[:args.games], opener=opener,
                              dictionary_source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    # Fingerprint implementation so edited code cannot silently mix into a run.
    code_hash = hashlib.sha256()
    for filename in ('core.py', 'solvers.py', 'batch.py', '__main__.py'):
        code_hash.update(Path(__file__).with_name(filename).read_bytes())
    manifest = json.loads(json.dumps(dict(schema_version=2, settings=settings, search=asdict(config),
                                         code_sha256=code_hash.hexdigest(), conditions=specs)))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding='utf-8'))
        if existing != manifest:
            parser.error('Settings, dictionaries, or code changed. Use a new --output directory.')
    else:
        if any(args.output.iterdir()):
            parser.error('Output directory is not empty and has no manifest; choose another directory.')
        atomic_json(manifest_path, manifest)
        snapshot = args.output / 'source'
        snapshot.mkdir()
        for filename in ('core.py', 'solvers.py', 'batch.py', '__main__.py'):
            (snapshot / filename).write_bytes(Path(__file__).with_name(filename).read_bytes())
        atomic_json(args.output / 'environment.json', dict(python=sys.version, platform=platform.platform(),
                    processor=platform.processor(), logical_cpus=os.cpu_count(),
                    created_utc=datetime.now(timezone.utc).isoformat(), cache_policy='cold_per_game',
                    workers=args.workers, timing_policy='planning elapsed under concurrent load'))
    game_dir = args.output / 'games'
    game_dir.mkdir(exist_ok=True)
    total = sum(len(s['answers']) for s in specs.values()) * args.repeats * 3
    tasks = []
    for condition, spec in specs.items():
        for index in range(len(spec['answers'])):
            for repeat in range(args.repeats):
                for name in ('entropy', 'guesses', 'win'):
                    path = game_dir / f'{condition}_A{index}_R{repeat}_{name}.json'
                    if not path.exists():
                        tasks.append((condition, index, repeat, name, str(path)))
    completed = total - len(tasks)
    print(f'{total} games planned; {completed} saved, {len(tasks)} pending; {args.workers} workers.', flush=True)
    run_started = perf_counter()
    pool = None
    try:
        if args.workers == 1:
            global _worker_specs, _worker_settings
            _worker_specs, _worker_settings = specs, settings
            results = map(run_task, tasks)
        elif tasks:
            pool = mp.get_context('spawn').Pool(args.workers, initializer=initialize_worker,
                                               initargs=(specs, settings))
            results = pool.imap_unordered(run_task, tasks, chunksize=1)
        else:
            results = iter(())
        for result in results:
            completed += 1
            print(f'[{completed}/{total}] {result["condition"]} {result["solver"]} '
                  f'answer={result["answer"]}: {"win" if result["solved"] else "fail"}, '
                  f'{result["turns"]} turns, {result["seconds"]:.2f}s planning', flush=True)
        if pool:
            pool.close()
            pool.join()
            pool = None
    except KeyboardInterrupt:
        print('\nStopped. Completed games are saved; repeat the same command to resume.', flush=True)
    finally:
        if pool:
            pool.terminate()
            pool.join()
        print(f'Invocation elapsed: {perf_counter()-run_started:.1f}s', flush=True)
        summarize(args.output)


if __name__ == '__main__':
    mp.freeze_support()
    main()
