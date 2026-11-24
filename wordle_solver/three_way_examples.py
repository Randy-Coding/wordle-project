"""Complete seed-matched three-way demo games and find contrasting outcomes."""
import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

from .personality import demo_task, path_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--information-win', type=Path,
        default=Path('output/personality_demo_seed879_100_win/demo_games'))
    parser.add_argument('--output', type=Path,
        default=Path('output/personality_demo_seed879_100_three_way'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--top', type=int, default=30)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    source_manifest = args.information_win/'manifest.json'
    if not source_manifest.exists():
        parser.error(f'Missing {source_manifest}; finish the seed-879 information/win run first')
    manifest = json.loads(source_manifest.read_text(encoding='utf-8'))
    settings = manifest['settings']
    if manifest.get('budget') != 6 or manifest.get('opener') != 'stare':
        parser.error('Expected six guesses and STARE')
    if settings != {'depth': 1, 'rollouts': 100, 'action_limit': 100, 'seed': 879}:
        parser.error(f'Expected the deployed demo settings; found {settings}')
    words, answers = tuple(manifest['words']), tuple(manifest['answers'])
    games = args.output/'games'
    games.mkdir(parents=True, exist_ok=True)
    target_manifest = dict(source=str(args.information_win.resolve()), words=words,
        answers=answers, settings=settings, budget=6, opener='stare', solver='guesses')
    target_manifest = json.loads(json.dumps(target_manifest))
    target = args.output/'manifest.json'
    if target.exists() and json.loads(target.read_text(encoding='utf-8')) != target_manifest:
        parser.error('Settings changed; use a new --output directory')
    if not target.exists():
        from .batch import atomic_json
        atomic_json(target, target_manifest)
    tasks = [(answer, words, settings, 'guesses',
              str(games/f'L5_N2315_B6_A{index}_R0_guesses.json'))
             for index,answer in enumerate(answers)
             if not (games/f'L5_N2315_B6_A{index}_R0_guesses.json').exists()]
    print(f'{len(tasks)} fewest-guesses games pending; completed games will be skipped.',flush=True)
    if args.workers == 1:
        results = map(demo_task,tasks)
        for index,result in enumerate(results,1):
            print(f'[{index}/{len(tasks)}] {result}',flush=True)
    elif tasks:
        with mp.get_context('spawn').Pool(args.workers) as pool:
            for index,result in enumerate(pool.imap_unordered(demo_task,tasks,chunksize=1),1):
                print(f'[{index}/{len(tasks)}] {result}',flush=True)

    rows = []
    missing = 0
    for index,answer in enumerate(answers):
        paths = {
            'information': args.information_win/'games'/f'L5_N2315_B6_A{index}_R0_information.json',
            'win': args.information_win/'games'/f'L5_N2315_B6_A{index}_R0_win.json',
            'guesses': games/f'L5_N2315_B6_A{index}_R0_guesses.json'}
        if not all(path.exists() for path in paths.values()):
            missing += 1
            continue
        records = {name: json.loads(path.read_text(encoding='utf-8')) for name,path in paths.items()}
        if any(record.get('answer') != answer or record.get('search_seed') != 879
               for record in records.values()):
            raise ValueError(f'Mismatched record for {answer}')
        if records['information']['solved'] and records['win']['solved'] and not records['guesses']['solved']:
            rows.append(dict(answer=answer.upper(),
                information_guesses=len(records['information']['turns']),
                win_guesses=len(records['win']['turns']),
                guesses_turns=len(records['guesses']['turns']),
                information_path=path_text(records['information']),
                win_path=path_text(records['win']),
                guesses_path=path_text(records['guesses'])))
    rows.sort(key=lambda row:(row['information_guesses']+row['win_guesses'],row['answer']))
    if rows:
        with (args.output/'examples.csv').open('w',newline='',encoding='utf-8') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    report = ['# Fewest guesses loses; information and win probability solve',
        f'Six guesses, STARE, depth 1, 100 rollouts, 100 actions, seed 879 for every answer.',
        f'{len(rows)} examples across {len(answers)-missing} complete matched trios.']
    for row in rows[:args.top]:
        report += [f'\n## {row["answer"]}',
            f'Information ({row["information_guesses"]}): {row["information_path"]} — solved.',
            f'Win probability ({row["win_guesses"]}): {row["win_path"]} — solved.',
            f'Fewest guesses ({row["guesses_turns"]}): {row["guesses_path"]} — failed.']
    (args.output/'examples.md').write_text('\n\n'.join(report),encoding='utf-8')
    print(f'Saved {args.output}; {len(rows)} requested examples; {missing} incomplete trios.',flush=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
