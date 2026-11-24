"""Bounded decision-state tuning; does not modify algorithms or run full games."""
import argparse
import csv
import json
import multiprocessing as mp
from math import log2
from pathlib import Path
from time import monotonic


def compare(connection, words, candidates, settings):
    try:
        from .core import State, feedback
        from .solvers import ExpectimaxSolver, SearchConfig
        decisions = {}
        elapsed = {}
        for objective in ('information', 'win'):
            feedback.cache_clear()
            started = monotonic()
            decisions[objective] = ExpectimaxSolver(objective, SearchConfig(**settings)).choose(
                State(candidates, 5), words)
            elapsed[objective] = monotonic()-started
        information, win = decisions['information'], decisions['win']
        common = set(information.values) & set(win.values)
        residuals = [abs(information.values[g] - log2(len(candidates)) - win.values[g]) for g in common]
        ga, gb = information.guess, win.guess
        both = ga in win.values and gb in information.values
        connection.send(dict(status='completed', information_guess=ga, win_guess=gb,
            different=ga != gb, information_seconds=elapsed['information'], win_seconds=elapsed['win'],
            common_actions=len(common), max_constant_offset_residual=max(residuals) if residuals else None,
            information_preference=information.values[ga]-information.values[gb] if both else None,
            win_preference=win.values[gb]-win.values[ga] if both else None))
    except Exception as error:
        connection.send(dict(status='error', error=str(error)))
    finally:
        connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('output/personality_demo_seed0_100/demo_games/manifest.json'))
    parser.add_argument('--output', type=Path, default=Path('output/personality_tuning'))
    parser.add_argument('--seconds', type=float, default=120, help='Overall compute time limit')
    parser.add_argument('--job-seconds', type=float, default=15, help='Time limit per paired decision')
    args = parser.parse_args()
    if min(args.seconds,args.job_seconds) <= 0:
        parser.error('Time limits must be positive')
    from .core import partition
    manifest = json.loads(args.source.read_text(encoding='utf-8'))
    words = tuple(manifest['words'])
    # After the fixed opener, RNG has not yet been consumed. Thus seed zero
    # faithfully reproduces a first planning decision, unlike resetting midgame.
    groups = sorted(partition(words,'stare').items(),key=lambda item:(-len(item[1]),item[0]))[:2]
    configs = [('baseline',1,100,100), ('more_rollouts',1,300,100),
               ('more_actions',1,100,300), ('deeper_small_sample',2,10,30)]
    context = mp.get_context('spawn')
    rows = []
    started = monotonic()
    for label,depth,rollouts,actions in configs:
        for pattern,candidates in groups:
            remaining = args.seconds-(monotonic()-started)
            if remaining <= 0:
                break
            settings = dict(depth=depth,rollouts=rollouts,action_limit=actions,seed=0)
            receiver,sender = context.Pipe(duplex=False)
            process = context.Process(target=compare,args=(sender,words,candidates,settings))
            process.start()
            sender.close()
            try:
                if receiver.poll(min(remaining,args.job_seconds)):
                    try:
                        result = receiver.recv()
                    except EOFError:
                        result = dict(status='worker_exited')
                else:
                    result = dict(status='timed_out')
            finally:
                if process.is_alive():
                    process.terminate()
                process.join()
                receiver.close()
            row = dict(configuration=label,feedback=''.join(map(str,pattern)),
                       candidates=len(candidates),**settings,**result)
            rows.append(row)
            print(f'{label}, {len(candidates)} candidates: {result}',flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output/'decisions.csv').open('w',newline='',encoding='utf-8') as stream:
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = ['# Isolated search-setting check',
              'Two largest candidate groups after STARE. Six-guess game, five remaining; seed 0. No full games run.',
              'Baseline: depth 1 / 100 rollouts / 100 actions. Other rows change rollout count, action count, or try a reduced-cost depth-2 setting.',
              'A near-zero constant-offset residual means information scores equal log2(candidate count) plus win scores on shared actions. Their rankings then coincide.',
              'Timeouts mean the setting exceeded the local limit, not that the algorithm failed. This is a diagnostic, not an optimal-configuration claim.']
    report += [f'- {r}' for r in rows]
    (args.output/'summary.md').write_text('\n\n'.join(report),encoding='utf-8')
    print(f'Saved {args.output}. Algorithms and prior data unchanged.',flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
