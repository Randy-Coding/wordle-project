"""Find saved games where an information probe wins and fewest guesses loses."""
import argparse
import csv
import json
from pathlib import Path

from .core import feedback


def path_text(game):
    return ' → '.join(turn['guess'].upper() for turn in game['turns'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path('output/followup_100'))
    parser.add_argument('--information',type=Path,
        default=Path('output/planned_information_v2/followup_100'))
    parser.add_argument('--output',type=Path,default=Path('output/saved_personality'))
    parser.add_argument('--size',type=int,choices=(2315,12972),default=2315)
    args=parser.parse_args()
    manifest=json.loads((args.base/'manifest.json').read_text(encoding='utf-8'))
    condition=f'L5_N{args.size}_B6'
    spec=manifest['conditions'][condition]
    candidates_initial=tuple(spec['words'])
    rows=[]
    for index,answer in enumerate(spec['answers']):
        paths={
            'information':args.information/'games'/f'{condition}_A{index}_R0_information.json',
            'guesses':args.base/'games'/f'{condition}_A{index}_R0_guesses.json',
            'win':args.base/'games'/f'{condition}_A{index}_R0_win.json'}
        if not all(path.exists() for path in paths.values()):
            continue
        games={name:json.loads(path.read_text(encoding='utf-8')) for name,path in paths.items()}
        if not (games['information']['solved'] and not games['guesses']['solved']):
            continue
        candidates=candidates_initial
        divergence=None
        for turn_index,(info_turn,guess_turn) in enumerate(
                zip(games['information']['turns'],games['guesses']['turns']),1):
            if info_turn['guess'] != guess_turn['guess']:
                divergence=dict(turn=turn_index,candidates=len(candidates),
                    information_guess=info_turn['guess'],guesses_guess=guess_turn['guess'],
                    information_is_possible=info_turn['guess'] in candidates,
                    guesses_is_possible=guess_turn['guess'] in candidates)
                break
            pattern=tuple(info_turn['feedback'])
            candidates=tuple(word for word in candidates
                             if feedback(info_turn['guess'],word)==pattern)
        if not divergence or divergence['information_is_possible']:
            continue
        info_win_differ=path_text(games['information']) != path_text(games['win'])
        rows.append(dict(seed=games['information']['search_seed'],answer=answer.upper(),
            information_win_differ=info_win_differ,**divergence,
            information_path=path_text(games['information']),
            guesses_path=path_text(games['guesses']),win_path=path_text(games['win'])))
    rows.sort(key=lambda row:(not row['information_win_differ'],row['turn'],row['answer']))
    args.output.mkdir(parents=True,exist_ok=True)
    if rows:
        with (args.output/'examples.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader();writer.writerows(rows)
    report=['# Information probe succeeds; fewest guesses fails',
        'Required: information solves; fewest guesses fails; at their first shared-state disagreement, information chooses a word that is not a possible answer.',
        f'{len(rows)} matching examples. The win-probability path is included only as extra context and is not part of the filter.']
    for row in rows[:30]:
        report += [f'\n## {row["answer"]} — seed {row["seed"]}',
            f'First disagreement on turn {row["turn"]} with {row["candidates"]} candidates.',
            f'Information chooses {row["information_guess"].upper()} (not a possible answer); fewest guesses chooses {row["guesses_guess"].upper()} ({"possible" if row["guesses_is_possible"] else "not possible"} as the answer).',
            f'Information versus win path differs: {row["information_win_differ"]}.',
            f'Information: {row["information_path"]} — solved.',
            f'Fewest guesses: {row["guesses_path"]} — failed.',
            f'Win probability: {row["win_path"]} — solved.']
    (args.output/'examples.md').write_text('\n\n'.join(report),encoding='utf-8')
    print(f'Saved {args.output}; {len(rows)} matching examples; '
          f'{sum(row["information_win_differ"] for row in rows)} also separate information from win.',flush=True)


if __name__=='__main__':
    main()
