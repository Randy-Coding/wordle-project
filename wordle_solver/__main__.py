"""Play one shared puzzle, not a batch experiment."""
import argparse
import json
from math import log2
from pathlib import Path
from random import Random
from time import perf_counter

from .core import State, feedback, load_dictionary
from .solvers import Decision, EntropySolver, ExpectimaxSolver, SearchConfig


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('Must be positive')
    return value


def main():
    run_started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary', type=Path, default=Path('wordle_resources/wordle_repo/math/data/shared/words/hello/len5/mystery.txt'))
    parser.add_argument('--length', type=positive, default=5)
    parser.add_argument('--size', type=positive, default=100)
    parser.add_argument('--budget', type=positive, default=6)
    parser.add_argument('--depth', type=positive, default=1)
    parser.add_argument('--rollouts', type=positive, default=10)
    parser.add_argument('--action-limit', type=positive, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--answer', help='Must be in the selected dictionary subset')
    parser.add_argument('--opener', default='stare', help='Fixed legal first guess (default STARE); auto lets each solver choose')
    parser.add_argument('--solver', choices=['all', 'entropy', 'guesses', 'win'], default='all')
    parser.add_argument('--output', type=Path, help='Optional JSON record of this single puzzle')
    args = parser.parse_args()
    try:
        legal = load_dictionary(args.dictionary, args.length, args.size, args.seed)
        opener = None if args.opener.lower() == 'auto' else args.opener.lower()
        if opener is not None and opener not in legal:
            parser.error('Fixed opener must be in the selected dictionary. Use --opener auto or choose a legal word.')
        answer = args.answer.lower() if args.answer else Random(args.seed + 1).choice(legal)
        if answer not in legal:
            parser.error('Answer is not in the selected subset. Change --size or --seed, or omit --answer.')
        config = SearchConfig(args.depth, args.rollouts, args.action_limit, args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    names = ['entropy', 'guesses', 'win'] if args.solver == 'all' else [args.solver]
    record = {'settings': {**vars(args), 'dictionary': str(args.dictionary),
                           'output': str(args.output) if args.output else None},
              'dictionary': legal, 'answer': answer, 'games': []}
    for name in names:
        game_started = perf_counter()
        solver = EntropySolver() if name == 'entropy' else ExpectimaxSolver(name, config)
        state = State(legal, args.budget)
        turns = []
        print(f'\n{name}: {len(legal)} words, {args.budget} guesses', flush=True)
        solved = False
        while state.remaining > 0:
            print(f'  Choosing with {len(state.candidates)} candidates ...', flush=True)
            # Only the engine below receives the actual hidden answer.
            forced = not turns and opener is not None
            decision = Decision(opener, {}, 0.0) if forced else solver.choose(state, legal)
            pattern = feedback(decision.guess, answer)
            before = len(state.candidates)
            state = state.observe(decision.guess, pattern)
            gained = log2(before / len(state.candidates))
            turns.append({'guess': decision.guess, 'feedback': pattern,
                          'candidates_before': before, 'candidates_after': len(state.candidates),
                          'seconds': decision.seconds, 'selected_value': decision.values.get(decision.guess),
                          'forced_opener': forced,
                          'leaf_rollouts': decision.leaf_rollouts,
                          'action_evaluations': decision.action_evaluations, 'information_bits': gained})
            colors = ''.join('.YG'[c] for c in pattern)
            print(f'  {len(turns)}. {decision.guess.upper()} {colors} | '
                  f'{len(state.candidates)} left | {decision.seconds:.3f}s | '
                  + ('fixed opener' if forced else f'value={decision.values[decision.guess]:.4f}'), flush=True)
            if decision.guess == answer:
                solved = True
                break
        game_seconds = perf_counter() - game_started
        planning_seconds = sum(turn['seconds'] for turn in turns)
        print(f'  {"Solved" if solved else "Failed"}; answer={answer.upper()} | '
              f'{game_seconds:.3f}s elapsed, {planning_seconds:.3f}s planning', flush=True)
        record['games'].append({'solver': name, 'solved': solved, 'turns': turns,
                                'elapsed_seconds': game_seconds, 'planning_seconds': planning_seconds})
    record['elapsed_seconds'] = perf_counter() - run_started
    print(f'\nTotal elapsed: {record["elapsed_seconds"]:.3f}s (excluding final JSON write)', flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(f'\nSaved {args.output}')


if __name__ == '__main__':
    main()
