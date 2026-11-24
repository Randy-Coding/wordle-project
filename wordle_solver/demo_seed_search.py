"""Search for a reproducible seed supporting both live-demo contrasts."""
import argparse
import json
import multiprocessing as mp
from pathlib import Path


def play(words, answer, objective, seed):
    from .batch import play as play_game
    from .core import feedback
    from .solvers import SearchConfig
    feedback.cache_clear()
    return play_game(objective, words, answer, 6,
                     SearchConfig(1, 100, 100, seed), 'stare', False)


def sequence(game):
    return ' → '.join(turn['guess'].upper() for turn in game['turns'])


def nonanswer_probes(words, game):
    from .core import feedback
    candidates=words
    probes=[]
    for turn in game['turns']:
        if turn['guess'] not in candidates:
            probes.append(turn['guess'].upper())
        pattern=tuple(turn['feedback'])
        candidates=tuple(word for word in candidates
                         if feedback(turn['guess'],word)==pattern)
    return probes


def check(task):
    seed,words,probes=task
    information=play(words,'mummy','information',seed)
    guesses=play(words,'mummy','guesses',seed)
    probe_guesses=nonanswer_probes(words,information)
    result=dict(seed=seed,
        mummy_information_solved=information['solved'],
        mummy_guesses_solved=guesses['solved'],
        mummy_nonanswer_probes=probe_guesses,
        mummy_information_path=sequence(information),
        mummy_guesses_path=sequence(guesses))
    result['mummy_match']=bool(information['solved'] and not guesses['solved'] and probe_guesses)
    if not result['mummy_match']:
        return result
    for answer in probes:
        info=play(words,answer,'information',seed)
        win=play(words,answer,'win',seed)
        if sequence(info)!=sequence(win):
            result.update(combined_match=True,comparison_word=answer.upper(),
                          comparison_information_path=sequence(info),
                          comparison_win_path=sequence(win),
                          comparison_information_solved=info['solved'],
                          comparison_win_solved=win['solved'])
            return result
    result['combined_match']=False
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dictionary',type=Path,
        default=Path('wordle_resources/wordle_repo/math/data/shared/words/mystery.txt'))
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--stop',type=int,default=2000,help='Exclusive upper seed bound')
    parser.add_argument('--workers',type=int,default=10)
    parser.add_argument('--output',type=Path,default=Path('output/demo_seed_search.json'))
    parser.add_argument('--comparison-words',nargs='+',
        default=['river','rower','viper','breed','creed','cried','derby','diver','odder','order'])
    args=parser.parse_args()
    if args.stop<=args.start or args.workers<1:
        parser.error('Use --stop greater than --start and positive --workers')
    from .batch import atomic_json
    from .core import load_dictionary
    words=load_dictionary(args.dictionary,5,None,0)
    comparison_words=tuple(word.lower() for word in args.comparison_words)
    if len(words) not in (2315,12972) or not {'stare','mummy',*comparison_words}<=set(words):
        parser.error('Use the original 2,315-word or expanded 12,972-word demo dictionary')
    tasks=((seed,words,comparison_words) for seed in range(args.start,args.stop))
    checked=0
    mummy_matches=[]
    combined=None
    pool=None
    try:
        pool=mp.get_context('spawn').Pool(args.workers)
        for result in pool.imap(check,tasks,chunksize=1):
            checked+=1
            if result['mummy_match']:
                mummy_matches.append(result)
                print(f'Seed {result["seed"]}: MUMMY match; combined={result.get("combined_match",False)}',flush=True)
            if result.get('combined_match'):
                combined=result
                pool.terminate();pool.join();pool=None
                break
            if checked%50==0:
                print(f'Checked {checked} seeds; latest completed seed {result["seed"]}',flush=True)
    finally:
        if pool:
            pool.terminate();pool.join()
    record=dict(settings=dict(dictionary_size=len(words),budget=6,opener='stare',depth=1,rollouts=100,action_limit=100),
                requested_seed_range=[args.start,args.stop],checked=checked,
                comparison_words=comparison_words,combined_match=combined,
                mummy_matches=mummy_matches)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    atomic_json(args.output,record)
    if combined:
        print(f'Found seed {combined["seed"]}: MUMMY plus {combined["comparison_word"]}.',flush=True)
        print(f'MUMMY information: {combined["mummy_information_path"]}',flush=True)
        print(f'MUMMY fewest: {combined["mummy_guesses_path"]}',flush=True)
        print(f'{combined["comparison_word"]} information: {combined["comparison_information_path"]}',flush=True)
        print(f'{combined["comparison_word"]} win: {combined["comparison_win_path"]}',flush=True)
    else:
        print(f'No combined match in {checked} seeds; found {len(mummy_matches)} MUMMY-only matches. Saved {args.output}.',flush=True)


if __name__=='__main__':
    mp.freeze_support()
    main()
