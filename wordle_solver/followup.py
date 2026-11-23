"""Planner-only follow-up using a previous run's exact dictionaries/answers."""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .__main__ import positive
from . import batch
from .core import State


def reuse_entropy(source, spec, budget, condition, source_condition):
    """Truncate an existing deterministic trajectory; never call a solver."""
    turns = source['turns'][:budget]
    if not turns or (not source['solved'] and len(source['turns']) < budget):
        raise ValueError('Source trajectory is too short for the requested budget')
    state = State(tuple(spec['words']), budget)
    for turn in turns:
        state = state.observe(turn['guess'], tuple(turn['feedback']))
    solved = turns[-1]['guess'] == source['answer']
    return dict(condition=condition, solver='entropy', answer=source['answer'],
                answer_index=source['answer_index'], repeat=0, search_seed=source['search_seed'],
                solved=solved, turns=turns, recovery_turns=[],
                total_guesses_until_solved=len(turns) if solved else None,
                official_ending_candidates=state.candidates,
                official_elapsed_seconds=None,
                reused_from_condition=source_condition, timing_origin='original_run_per_turn_timings',
                recovery_policy=None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/main'))
    parser.add_argument('--output', type=Path, default=Path('output/followup_100'))
    parser.add_argument('--workers', type=positive, default=6)
    parser.add_argument('--mode', choices=['budgets', 'lengths'], default='budgets',
                        help='Original five-letter budget sweep, or 4/6/8-letter rerun at six guesses')
    parser.add_argument('--budgets', type=positive, nargs='+', default=None)
    parser.add_argument('--rollouts', type=positive, default=100)
    args = parser.parse_args()
    original = json.loads((args.source/'manifest.json').read_text(encoding='utf-8'))
    specs = {}
    source_map = {}
    budgets = args.budgets if args.budgets is not None else ([6] if args.mode == 'lengths' else [3, 4, 6])
    if args.mode == 'lengths' and budgets != [6]:
        parser.error('Length mode preserves the six-guess conditions; omit --budgets')
    if max(budgets) > 6:
        parser.error('This follow-up reuses six-guess entropy traces: budgets must be <= 6')
    source_keys = (['L4_N2315_B6', 'L6_N2315_B6', 'L8_N2315_B6'] if args.mode == 'lengths'
                   else ['L5_N2315_B6', 'L5_N12972_B6'])
    expected_openers = {4: 'rate', 5: 'stare', 6: 'retain', 8: 'reaction'}
    for source_key in source_keys:
        base = original['conditions'][source_key]
        if base['opener'] != expected_openers[base['length']] or len(base['answers']) != 1000:
            parser.error(f'Expected original fixed opener and 1,000 answers for {source_key}')
        for budget in sorted(set(budgets)):
            key = f'L{base["length"]}_N{base["size"]}_B{budget}'
            specs[key] = {**base, 'budget': budget}
            source_map[key] = source_key
    settings = dict(seed=original['settings']['seed'], depth=1, rollouts=args.rollouts,
                    action_limit=100, recovery=original['settings']['recovery'], workers=args.workers,
                    source=str(args.source.resolve()), output=str(args.output.resolve()))
    settings['mode'] = args.mode
    digest = hashlib.sha256()
    for name in ('core.py', 'solvers.py', 'batch.py', 'followup.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    manifest = dict(schema_version=2, settings=settings, conditions=specs,
                    code_sha256=digest.hexdigest(),
                    source_manifest_sha256=hashlib.sha256((args.source/'manifest.json').read_bytes()).hexdigest(),
                    entropy_reused=True, source_conditions=source_map)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output/'manifest.json'
    # Normalize tuples/lists to compare JSON representations on resume.
    manifest = json.loads(json.dumps(manifest))
    if target.exists():
        if json.loads(target.read_text(encoding='utf-8')) != manifest:
            parser.error('Run settings or code changed; choose a new output directory')
    else:
        if any(args.output.iterdir()):
            parser.error('Output must be empty or contain a matching manifest')
        batch.atomic_json(target, manifest)
        snapshot = args.output/'source'
        snapshot.mkdir()
        for name in ('core.py', 'solvers.py', 'batch.py', 'followup.py'):
            (snapshot/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        batch.atomic_json(args.output/'environment.json', dict(python=sys.version,
            platform=platform.platform(), workers=args.workers,
            created_utc=datetime.now(timezone.utc).isoformat(),
            timing_policy='planner cold-cache games under concurrent load; entropy timings reused'))
    games = args.output/'games'
    games.mkdir(exist_ok=True)
    tasks = []
    # Validate/import existing entropy records before scheduling expensive work.
    print(f'Preparing reused entropy records for {len(specs)} conditions ...', flush=True)
    for condition, spec in specs.items():
        print(f'  Preparing {condition}', flush=True)
        for index, answer in enumerate(spec['answers']):
            entropy_path = games/f'{condition}_A{index}_R0_entropy.json'
            if not entropy_path.exists():
                source_path = args.source/'games'/f'{source_map[condition]}_A{index}_R0_entropy.json'
                source = json.loads(source_path.read_text(encoding='utf-8'))
                if source['answer'] != answer:
                    raise ValueError(f'Answer mismatch: {source_path}')
                result = reuse_entropy(source, spec, spec['budget'], condition, source_map[condition])
                result['reused_from_file'] = str(source_path)
                batch.atomic_json(entropy_path, result)
            for name in ('guesses', 'win'):
                path = games/f'{condition}_A{index}_R0_{name}.json'
                if not path.exists():
                    tasks.append((condition, index, 0, name, str(path)))
    planned = sum(len(s['answers']) for s in specs.values()) * 2
    completed = planned - len(tasks)
    print(f'{planned} planner games; {completed} saved; {len(tasks)} pending. Entropy reused, not run.', flush=True)
    pool = None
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
            completed += 1
            print(f'[{completed}/{planned}] {result["condition"]} {result["solver"]}: '
                  f'{"win" if result["solved"] else "fail"}, {result["turns"]} turns, '
                  f'{result["seconds"]:.2f}s planning', flush=True)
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


if __name__ == '__main__':
    mp.freeze_support()
    main()
