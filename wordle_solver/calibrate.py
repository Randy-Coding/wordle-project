"""Bounded configuration calibration; run with python -m wordle_solver.calibrate."""
import argparse
import itertools
import json
import multiprocessing as mp
from pathlib import Path
from random import Random
from time import perf_counter

from .__main__ import positive
from .core import State, feedback, load_dictionary, partition
from .solvers import ExpectimaxSolver, SearchConfig


def worker(connection, words, candidates, budget, objective, depth, rollouts, limit, seed):
    try:
        result = ExpectimaxSolver(objective, SearchConfig(depth, rollouts, limit, seed)).choose(
            State(candidates, budget), words)
        connection.send(dict(status='ok', guess=result.guess, seconds=result.seconds,
                             estimated_value=result.values[result.guess],
                             leaf_rollouts=result.leaf_rollouts))
    except Exception as error:
        connection.send(dict(status='error', error=repr(error)))
    finally:
        connection.close()


def bounded_decision(context, seconds, *arguments):
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=worker, args=(sender, *arguments))
    started = perf_counter()
    process.start()
    sender.close()
    try:
        if receiver.poll(seconds):
            try:
                result = receiver.recv()
            except EOFError:
                result = dict(status='error', error='Worker exited without a result')
        else:
            result = dict(status='timeout')
    except KeyboardInterrupt:
        process.terminate()
        raise
    finally:
        if process.is_alive():
            process.terminate()
        process.join()
        receiver.close()
    result['wall_seconds'] = perf_counter() - started
    return result


def quality(words, candidates, guess, budget, objective):
    """Exact first-move value with exact random-compatible continuation.

    Small candidate sets only. This is a common-policy diagnostic, not an
    optimal-play oracle or a high-budget planner ground truth.
    """
    from functools import lru_cache

    @lru_cache(None)
    def continuation(group, remaining):
        if objective == 'win' and remaining <= 0:
            return 0.0
        return sum(move(group, g, remaining) for g in group) / len(group)

    def move(group, action, remaining):
        total = 0.0
        for subset in partition(group, action).values():
            solved = subset == (action,)
            future = 0 if solved else continuation(subset, remaining - 1)
            reward = -1 + future if objective == 'guesses' else (1 if solved else future)
            total += len(subset) / len(group) * reward
        return total

    return move(candidates, guess, budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary', type=Path, default=Path('wordle_resources/wordle_repo/math/data/shared/words/mystery.txt'))
    parser.add_argument('--opener', default='stare')
    parser.add_argument('--depths', type=positive, nargs='+', default=[1, 2])
    parser.add_argument('--rollouts', type=positive, nargs='+', default=[10, 25, 50])
    parser.add_argument('--action-limit', type=positive, default=100)
    parser.add_argument('--decision-seconds', type=positive, default=8)
    parser.add_argument('--total-seconds', type=positive, default=180)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=Path, default=Path('output/calibration.json'))
    args = parser.parse_args()
    started = perf_counter()
    words = load_dictionary(args.dictionary, len(args.opener), None, args.seed)
    opener = args.opener.lower()
    if opener not in words:
        parser.error('Opener must belong to the dictionary')
    groups = [g for g in partition(words, opener).values() if len(g) > 1]
    if not groups:
        parser.error('Need unresolved post-opening states')
    groups.sort(key=lambda g: (len(g), g))
    # Select complete reachable feedback groups; never truncate a belief state.
    moderate = min(groups, key=lambda g: abs(len(g) - 20))
    hard = max(groups, key=len)
    small = min(groups, key=lambda g: abs(len(g) - 6))
    cases = [('small', small, 2), ('moderate', moderate, 5), ('hard_tight', hard, 2)]
    configs = list(itertools.product(sorted(set(args.depths)), sorted(set(args.rollouts))))
    record = dict(settings={**vars(args), 'dictionary': str(args.dictionary), 'output': str(args.output)},
                  dictionary=words,
                  cases=[dict(name=n, candidates=c, remaining=b) for n, c, b in cases],
                  results=[], recommendation=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        record['elapsed_seconds'] = perf_counter() - started
        temporary = args.output.with_suffix('.tmp')
        temporary.write_text(json.dumps(record, indent=2), encoding='utf-8')
        temporary.replace(args.output)

    context = mp.get_context('spawn')
    try:
        # Cases outermost: every configuration gets the same early cases before
        # moving on. A total-limit interruption must not create a false winner.
        for name, candidates, budget in cases:
            for objective in ('guesses', 'win'):
                order = list(configs)
                Random(f'{args.seed}:{name}:{objective}').shuffle(order)
                for depth, rollouts in order:
                    left = args.total_seconds - (perf_counter() - started)
                    if left < 1:
                        raise TimeoutError
                    print(f'{name}: {len(candidates)} candidates, {objective}, depth={depth}, '
                          f'rollouts={rollouts}', flush=True)
                    result = bounded_decision(context, min(args.decision_seconds, left),
                                              words, candidates, budget, objective, depth,
                                              rollouts, args.action_limit, args.seed)
                    result.update(case=name, objective=objective, depth=depth, rollouts=rollouts)
                    # Exact random-policy recursion is restricted to small states
                    # to keep analysis work small. Larger cases get no fake oracle.
                    if result['status'] == 'ok' and len(candidates) <= 10:
                        result['common_policy_value'] = quality(words, candidates, result['guess'], budget, objective)
                    record['results'].append(result)
                    print(f'  {result["status"]}: {result.get("guess", "-")} '
                          f'({result["wall_seconds"]:.2f}s wall)', flush=True)
                    save()
    except TimeoutError:
        print('Total calibration allowance reached; partial results saved.', flush=True)
    except KeyboardInterrupt:
        print('Stopped; partial results saved.', flush=True)

    # Recommend only from configurations completing EVERY shared case/objective.
    complete = []
    for depth, rollouts in configs:
        rows = [r for r in record['results'] if (r['depth'], r['rollouts']) == (depth, rollouts)]
        if len(rows) == len(cases) * 2 and all(r['status'] == 'ok' for r in rows):
            complete.append((depth, rollouts, rows))
    if complete:
        # Screen by exact small-state common-policy quality, then choose speed.
        # This is explicitly heuristic; objectives' numerical scales stay separate.
        qualifying = []
        for depth, rollouts, rows in complete:
            acceptable = True
            for row in rows:
                if 'common_policy_value' not in row:
                    continue
                peers = [r['common_policy_value'] for _, _, rs in complete for r in rs
                         if r['case'] == row['case'] and r['objective'] == row['objective']
                         and 'common_policy_value' in r]
                if max(peers) - row['common_policy_value'] > 0.02:
                    acceptable = False
            if acceptable:
                qualifying.append((sum(r['seconds'] for r in rows), depth, rollouts))
        if qualifying:
            _, depth, rollouts = min(qualifying)
            record['recommendation'] = dict(depth=depth, rollouts=rollouts,
                basis='Fastest fully completed configuration within 0.02 of the best small-state common-policy score in each objective; provisional, not globally optimal')
    save()
    print(f'\nSaved {args.output}', flush=True)
    print(f'Practical recommendation: {record["recommendation"]}', flush=True)
    if record['recommendation'] is None:
        print('No defensible automatic choice from the completed checks; inspect timeouts and partial coverage.')


if __name__ == '__main__':
    mp.freeze_support()
    main()
