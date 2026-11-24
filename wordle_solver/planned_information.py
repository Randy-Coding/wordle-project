"""Run only information-planning games on saved experiment schedules."""
import argparse
import hashlib
import json
import multiprocessing as mp
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import batch
from .__main__ import positive


def prepare_manifest(source, output, workers, depth, rollouts):
    old = json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    if old['settings'].get('rollouts') != 100:
        raise ValueError(f'{source}: expected 100-rollout comparison dataset')
    if old['settings'].get('action_limit') != 100 or old['settings'].get('depth') != 1:
        raise ValueError(f'{source}: expected depth 1 and 100 actions')
    specs = old['conditions']
    settings = dict(seed=old['settings']['seed'], depth=depth, rollouts=rollouts,
                    action_limit=100, recovery=old['settings'].get('recovery', False), workers=workers)
    digest = hashlib.sha256()
    filenames = ('core.py', 'solvers.py', 'batch.py', 'planned_information.py')
    for name in filenames:
        digest.update(Path(__file__).with_name(name).read_bytes())
    manifest = dict(schema_version=2, conditions=specs, settings=settings,
        objective='information', objective_version=2,
        score_units='expected cumulative bits plus one completion point for a budgeted correct guess',
        information_horizon='remaining game budget',
        continuation='random compatible guesses; same policy as other planners',
        interpretation='Information plus explicit completion reward; final decision restricted to candidates. Random-compatible rollouts submit the secret to earn completion. Not pure Shannon entropy and not a lexicographic win objective.',
        source_run=str(source.resolve()),
        source_manifest_sha256=hashlib.sha256((source/'manifest.json').read_bytes()).hexdigest(),
        code_sha256=digest.hexdigest())
    output.mkdir(parents=True, exist_ok=True)
    target = output/'manifest.json'
    if target.exists():
        if json.loads(target.read_text(encoding='utf-8')) != manifest:
            raise ValueError(f'{output}: settings/source/code changed; use a new output directory')
    else:
        if any(output.iterdir()):
            raise ValueError(f'{output}: directory is not empty')
        batch.atomic_json(target, manifest)
        snapshot = output/'source'
        snapshot.mkdir()
        for name in filenames:
            (snapshot/name).write_bytes(Path(__file__).with_name(name).read_bytes())
        batch.atomic_json(output/'environment.json', dict(python=sys.version,platform=platform.platform(),
            workers=workers,created_utc=datetime.now(timezone.utc).isoformat(),
            timing_policy='cold per game, elapsed planning under concurrent load'))
    return specs, settings


def run(source, output, args):
    specs, settings = prepare_manifest(source, output, args.workers, args.depth, args.rollouts)
    games = output/'games'
    games.mkdir(exist_ok=True)
    tasks = [(condition,index,0,'information',str(games/f'{condition}_A{index}_R0_information.json'))
             for condition,spec in specs.items() for index in range(len(spec['answers']))
             if not (games/f'{condition}_A{index}_R0_information.json').exists()]
    total = sum(len(s['answers']) for s in specs.values())
    done = total-len(tasks)
    print(f'{source}: {total} information-planning games; {done} saved; {len(tasks)} pending.',flush=True)
    pool = None
    try:
        if args.workers == 1:
            batch._worker_specs,batch._worker_settings = specs,settings
            results = map(batch.run_task,tasks)
        elif tasks:
            pool = mp.get_context('spawn').Pool(args.workers,initializer=batch.initialize_worker,initargs=(specs,settings))
            results = pool.imap_unordered(batch.run_task,tasks,chunksize=1)
        else:
            results = iter(())
        for result in results:
            done += 1
            print(f'[{done}/{total}] {result["condition"]} {result["answer"]}: '
                  f'{"win" if result["solved"] else "fail"}, {result["turns"]} turns, {result["seconds"]:.2f}s',flush=True)
        if pool:
            pool.close(); pool.join(); pool=None
    finally:
        if pool:
            pool.terminate(); pool.join()
        batch.summarize(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources',type=Path,nargs='+',default=[Path('output/followup_100'),Path('output/lengths_100'),Path('output/tricky_words')])
    parser.add_argument('--output',type=Path,default=Path('output/planned_information_v2'))
    parser.add_argument('--workers',type=positive,default=6)
    parser.add_argument('--depth',type=positive,default=1)
    parser.add_argument('--rollouts',type=positive,default=100)
    args=parser.parse_args()
    # Fail up front if one of the requested sources is unavailable.
    for source in args.sources:
        if not (source/'manifest.json').exists():
            parser.error(f'Missing {source}/manifest.json; supply only completed sources with --sources')
    if len({p.name for p in args.sources}) != len(args.sources):
        parser.error('Source directory basenames must be unique')
    if args.depth != 1 or args.rollouts != 100:
        print('Note: settings differ from the existing planners; this is a separate configuration comparison.',flush=True)
    try:
        for source in args.sources:
            run(source,args.output/source.name,args)
    except KeyboardInterrupt:
        print('Stopped. Repeat the same command to resume.',flush=True)


if __name__=='__main__':
    mp.freeze_support()
    main()
