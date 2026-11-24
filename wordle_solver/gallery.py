"""Generate a static research gallery from saved results, never solver calls.

Requires matplotlib. Run manually: python -m wordle_solver.gallery
"""
import argparse
import csv
import html
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean
from itertools import combinations, chain

BASE_NAMES = {'entropy': 'Greedy information', 'guesses': 'Fewest guesses', 'win': 'Win probability'}
COLORS = {'entropy': '#287ca1', 'guesses': '#9467a2', 'win': '#24865c', 'information': '#c87924'}


def number(row, key):
    value = row.get(key)
    return float(value) if value not in ('', None) else None


def read_summary(path):
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ('length', 'size', 'budget', 'games'):
            row[key] = int(row[key])
    return rows


def main():
    if '--full-gallery' not in sys.argv:
        from .presentation_visuals import main as presentation_main
        return presentation_main()
    sys.argv.remove('--full-gallery')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-data', type=Path, default=Path('output/followup_100'))
    parser.add_argument('--length-data', type=Path, default=Path('output/lengths_100'))
    parser.add_argument('--tricky-data', type=Path, default=Path('output/tricky_words'))
    parser.add_argument('--planned-data', type=Path, default=Path('output/planned_information'))
    parser.add_argument('--without-planned', action='store_true', help='Show only the three original approaches')
    parser.add_argument('--output', type=Path, default=Path('output/gallery'))
    parser.add_argument('--examples', nargs='+', default=['foyer', 'caulk', 'piney', 'trove'])
    args = parser.parse_args()
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap, BoundaryNorm
    except ImportError:
        parser.error('Install plotting dependency first: python -m pip install matplotlib')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    args.output.mkdir(parents=True, exist_ok=True)
    cards, warnings, sources, extra_folders = [], [], {}, {}
    NAMES = dict(BASE_NAMES)
    if not args.without_planned:
        NAMES['information'] = 'Planned information v1'
        warnings.append('Planned information v1 uses the earlier information-only objective. '
                        'It does not include the completion reward in the corrected version currently being evaluated.')

    def save(fig, group, slug, title, explanation):
        folder = args.output/group
        folder.mkdir(exist_ok=True)
        fig.suptitle(title, fontsize=14)
        fig.text(.01, .012, 'Shared fixed opener; planner depth 1, 100 rollouts, 100-action mixture. '
                 'Greedy timing reused where labeled.' +
                 (' Planned information = earlier v1 objective.' if 'information' in NAMES else ''), fontsize=7)
        fig.tight_layout(rect=(0, .05, 1, .94))
        stem = folder/slug
        fig.savefig(stem.with_suffix('.png'), dpi=180)
        fig.savefig(stem.with_suffix('.svg'))
        plt.close(fig)
        cards.append(dict(group=group, slug=slug, title=title, explanation=explanation,
                          png=f'{group}/{slug}.png', svg=f'{group}/{slug}.svg'))
        print(f'Saved {group}/{slug}', flush=True)

    for label, folder in [('budgets', args.budget_data), ('lengths', args.length_data), ('tricky', args.tricky_data)]:
        if not (folder/'summary.csv').exists():
            warnings.append(f'Missing {label} dataset: {folder}; its figures are skipped.')
            continue
        manifest = json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
        if manifest.get('settings', {}).get('rollouts') != 100:
            raise ValueError(f'{folder} is not a 100-rollout run; refusing to silently mix configurations')
        if manifest['settings'].get('depth') != 1 or manifest['settings'].get('action_limit') != 100:
            raise ValueError(f'{folder} has different depth/action settings than the gallery labels')
        rows = read_summary(folder/'summary.csv')
        if not args.without_planned:
            planned = args.planned_data / {'budgets': 'followup_100', 'lengths': 'lengths_100', 'tricky': 'tricky_words'}[label]
            if not (planned/'summary.csv').exists():
                warnings.append(f'Missing planned-information results for {label}; comparison skipped: {planned}')
                continue
            planned_manifest = json.loads((planned/'manifest.json').read_text(encoding='utf-8'))
            if planned_manifest.get('objective_version', 1) != 1:
                raise ValueError('This gallery labels planned information as v1; use the saved v1 results here')
            for key in ('depth', 'rollouts', 'action_limit'):
                if planned_manifest['settings'].get(key) != manifest['settings'].get(key):
                    raise ValueError(f'{planned}: mismatched {key}')
            for condition, specification in manifest['conditions'].items():
                if planned_manifest['conditions'].get(condition) != specification:
                    raise ValueError(f'{planned}: mismatched condition {condition}')
            rows += read_summary(planned/'summary.csv')
            extra_folders[label] = planned
        sources[label] = (folder, rows, manifest)

    # Summary-based figures: independently complete conditions are required.
    for label, (folder, rows, manifest) in sources.items():
        grouped = defaultdict(list)
        for row in rows:
            grouped[row['condition']].append(row)
        complete = []
        for condition, group in grouped.items():
            expected = len(manifest['conditions'][condition]['answers'])
            if {r['solver'] for r in group} != set(NAMES) or any(r['games'] != expected for r in group):
                warnings.append(f'Skipped incomplete condition {label}/{condition}')
                continue
            complete.extend(group)
        sources[label] = (folder, complete, manifest)
        export = args.output/f'{label}_summary.csv'
        if rows:
            with export.open('w', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
                writer.writeheader()
                writer.writerows(complete)
        for condition in sorted({r['condition'] for r in complete}):
            group = sorted([r for r in complete if r['condition'] == condition], key=lambda r: list(NAMES).index(r['solver']))
            budget = group[0]['budget']
            fig, ax = plt.subplots(figsize=(7, 4))
            for row in group:
                ax.plot(range(1, budget+1), [100*number(row, f'solved_by_{i}') for i in range(1,budget+1)],
                        marker='o', label=NAMES[row['solver']], color=COLORS[row['solver']])
            ax.axvline(budget, color='#999999', ls='--', lw=1)
            ax.set(xlabel='Guess number', ylabel='Answers solved (%)', ylim=(0, 103), xticks=range(1,budget+1))
            ax.legend()
            save(fig, 'race_curves', f'{label}_{condition}', f'Race to solve: {condition}',
                 f'{group[0]["games"]} matched answers. Each strategy plans for the displayed budget; curves from different budgets are different policies.')
            fig, ax = plt.subplots(figsize=(7,4))
            bottom = [0.] * len(group)
            cmap = plt.get_cmap('viridis')
            for i in range(1,budget+1):
                heights = [100*json.loads(r['successful_guess_counts']).get(str(i),0)/r['games'] for r in group]
                ax.bar(range(len(group)), heights, bottom=bottom, color=cmap(i/(budget+1)), label=f'{i} guesses')
                bottom = [a+b for a,b in zip(bottom,heights)]
            ax.bar(range(len(group)), [100-number(r,'solve_rate')*100 for r in group], bottom=bottom,
                   color='#d45b55', hatch='//', label='Failed')
            ax.set(xticks=range(len(group)), xticklabels=[NAMES[r['solver']] for r in group], ylabel='Games (%)', ylim=(0,100))
            ax.tick_params(axis='x', labelrotation=15, labelsize=8)
            ax.legend(bbox_to_anchor=(1.01,1), loc='upper left')
            save(fig, 'distributions', f'{label}_{condition}', f'Guess distribution: {condition}',
                 'Failures remain visible; they are not assigned an invented successful guess count.')

    metrics = [('solve_rate', 'Solve rate (%)', 100), ('mean_guesses_wins', 'Mean guesses among wins', 1),
               ('mean_game_seconds', 'Mean planning seconds / game', 1)]

    def trends(rows, xkey, group, slug, title):
        fig, axes = plt.subplots(1,3,figsize=(13,4))
        for ax, (metric, ylabel, factor) in zip(axes,metrics):
            for solver in NAMES:
                series = sorted([r for r in rows if r['solver']==solver], key=lambda r:r[xkey])
                xs, ys = [], []
                for row in series:
                    value = (number(row,'total_planning_seconds')/row['games'] if metric=='mean_game_seconds' else number(row,metric))
                    if value is not None:
                        xs.append(row[xkey]); ys.append(value*factor)
                ax.plot(xs,ys,marker='o',color=COLORS[solver],label=NAMES[solver])
            ax.set(xlabel=xkey.replace('_',' ').title(),ylabel=ylabel)
            if metric=='solve_rate': ax.set_ylim(0,103)
            if metric=='mean_game_seconds': ax.set_yscale('log')
        axes[0].legend(fontsize=8)
        save(fig,group,slug,title,'Successful-only averages must be interpreted alongside solve rates. Runtime uses log scale and includes the fixed opener at zero planning cost.')

    if 'budgets' in sources:
        rows = sources['budgets'][1]
        for size in sorted({r['size'] for r in rows}):
            trends([r for r in rows if r['size']==size], 'budget','budget',f'size_{size}',f'Guess-budget effects: {size:,} words')
        for budget in sorted({r['budget'] for r in rows}):
            trends([r for r in rows if r['budget']==budget], 'size','dictionary',f'budget_{budget}',f'Dictionary-size effects: budget {budget}')
    if 'lengths' in sources:
        rows = list(sources['lengths'][1])
        if 'budgets' in sources:
            rows += [r for r in sources['budgets'][1] if r['size']==2315 and r['budget']==6 and r['length']==5]
        trends(rows,'length','length','length_comparison','Word-length effects: 2,315 words, six guesses')

    for label, (_,rows,_) in sources.items():
        fig,ax = plt.subplots(figsize=(8,5))
        for solver in NAMES:
            subset = [r for r in rows if r['solver']==solver]
            ax.scatter([number(r,'total_planning_seconds')/r['games'] for r in subset],
                       [100*number(r,'solve_rate') for r in subset], color=COLORS[solver],label=NAMES[solver])
            for row in subset:
                ax.annotate(row['condition'],(number(row,'total_planning_seconds')/row['games'],100*number(row,'solve_rate')),
                            fontsize=6,xytext=(3,3),textcoords='offset points')
        ax.set(xscale='log',xlabel='Mean planning seconds / game (log scale)',ylabel='Solve rate (%)',ylim=(0,103))
        ax.legend()
        save(fig,'computation',label,f'Computation and reliability: {label}',
             'Elapsed planning under concurrent load. Entropy times in follow-up datasets come from the original run; no fresh matched-machine benchmark is implied.')

    # Read game data one file at a time; keep only compact per-answer metrics.
    for label,(folder,rows,manifest) in sources.items():
        approved = {r['condition'] for r in rows}
        games = defaultdict(dict)
        examples = defaultdict(dict)
        record_folders = [folder] + ([extra_folders[label]] if label in extra_folders else [])
        for index,path in enumerate(chain.from_iterable(sorted((item/'games').glob('*.json')) for item in record_folders)):
            game = json.loads(path.read_text(encoding='utf-8'))
            if game['condition'] not in approved: continue
            key = (game['condition'],game['answer'],game.get('repeat',0))
            games[key][game['solver']] = dict(solved=game['solved'],guesses=len(game['turns']),
                                             seconds=sum(t['seconds'] for t in game['turns']))
            if label=='tricky' and game['answer'] in args.examples:
                examples[(game['condition'],game['answer'])][game['solver']] = [
                    (t['guess'],t['candidates_after']) for t in game['turns']]
            if (index+1)%1000==0: print(f'{label}: read {index+1} game records',flush=True)
        conditions=sorted({key[0] for key in games})
        pair_rows=[]
        for condition in conditions:
            matched=[(key[1],value) for key,value in games.items() if key[0]==condition and set(value)==set(NAMES)]
            pairs = list(combinations(NAMES, 2))
            for left,right in pairs:
                a_only=sum(g[left]['solved'] and not g[right]['solved'] for _,g in matched)
                b_only=sum(g[right]['solved'] and not g[left]['solved'] for _,g in matched)
                both=sum(g[left]['solved'] and g[right]['solved'] for _,g in matched)
                neither=len(matched)-a_only-b_only-both
                pair_rows.append(dict(condition=condition,left=left,right=right,matched=len(matched),
                                      left_only=a_only,right_only=b_only,both=both,neither=neither))
            if not matched: continue
            fig,ax=plt.subplots(figsize=(7,4))
            runtime_values=[[max(g[s]['seconds'],1e-6) for _,g in matched] for s in NAMES]
            boxes=ax.boxplot(runtime_values,patch_artist=True,showfliers=False)
            for box,solver in zip(boxes['boxes'],NAMES): box.set_facecolor(COLORS[solver])
            ax.set(xticks=range(1,len(NAMES)+1),xticklabels=list(NAMES.values()),yscale='log',ylabel='Planning seconds / game (log scale)')
            ax.tick_params(axis='x', labelrotation=15, labelsize=8)
            save(fig,'runtime_distributions',f'{label}_{condition}',f'Runtime distribution: {condition}',
                 'Box = middle 50%; line = median; whiskers use 1.5 IQR. Outliers hidden for legibility, not removed from data. Times below one microsecond plotted at that floor.')
            table_rows=[]
            for solver in NAMES:
                wins=[g[solver]['guesses'] for _,g in matched if g[solver]['solved']]
                table_rows.append([NAMES[solver],str(len(wins)),str(len(matched)-len(wins)),
                                   f'{mean(wins):.3f}' if wins else '—',str(min(wins)) if wins else '—',
                                   str(max(wins)) if wins else '—'])
            fig,ax=plt.subplots(figsize=(9,3));ax.axis('off')
            table=ax.table(cellText=table_rows,colLabels=['Approach','Wins','Failures','Mean (wins)','Best (wins)','Worst (wins)'],loc='center',cellLoc='center')
            table.auto_set_font_size(False);table.set_fontsize(10);table.scale(1,1.8)
            save(fig,'summary_tables',f'{label}_{condition}',f'Outcome summary: {condition}',
                 'Best/worst and mean are among successful games only. Failures are separate; this table does not assign them a successful completion count.')
            fig,axes=plt.subplots((len(pairs)+2)//3,3,figsize=(12,4*((len(pairs)+2)//3)), squeeze=False)
            for ax,pair in zip(axes.flat,pair_rows[-len(pairs):]):
                ax.bar(['Left only','Both','Right only','Neither'],[pair['left_only'],pair['both'],pair['right_only'],pair['neither']],
                       color=[COLORS[pair['left']],'#9aabb5',COLORS[pair['right']],'#d45b55'])
                ax.set_title(f'{NAMES[pair["left"]]} vs\n{NAMES[pair["right"]]}',fontsize=10)
                ax.tick_params(axis='x',labelrotation=35)
                ax.set_ylabel('Matched answers')
            save(fig,'head_to_head',f'{label}_{condition}',f'Who solves which puzzles? {condition}',
                 'Counts compare the same answers. A net advantage can conceal different individual successes.')
            if label=='tricky':
                matched.sort(key=lambda item:item[0])
                budget=manifest['conditions'][condition]['budget']
                matrix=[[g[s]['guesses'] if g[s]['solved'] else budget+1 for s in NAMES] for _,g in matched]
                fig,ax=plt.subplots(figsize=(6,max(6,len(matched)*.25)))
                colors=[plt.get_cmap('YlGnBu')(i/(budget+1)) for i in range(budget+1)]+['#d45b55']
                cmap=ListedColormap(colors)
                ax.imshow(matrix,cmap=cmap,norm=BoundaryNorm([i-.5 for i in range(budget+3)],cmap.N),aspect='auto')
                ax.set(xticks=range(len(NAMES)),xticklabels=list(NAMES.values()),yticks=range(len(matched)),yticklabels=[a.upper() for a,_ in matched])
                ax.tick_params(axis='x', labelrotation=20, labelsize=8)
                for i,row in enumerate(matrix):
                    for j,v in enumerate(row): ax.text(j,i,'F' if v>budget else str(v),ha='center',va='center',fontsize=8)
                save(fig,'tricky_words',condition,f'Tricky-word outcomes: budget {budget}',
                     'Numbers are guesses to solve; F means failure. This user-selected word set is not a representative sample.')
                fig,ax=plt.subplots(figsize=(10,4))
                both=[(a,g['win']['guesses']-g['guesses']['guesses']) for a,g in matched if g['win']['solved'] and g['guesses']['solved']]
                both.sort(key=lambda item:(item[1],item[0]))
                ax.bar(range(len(both)),[d for _,d in both],color=['#24865c' if d<0 else '#9467a2' for _,d in both])
                ax.axhline(0,color='black',lw=.8)
                ax.set(xticks=range(len(both)),xticklabels=[a.upper() for a,_ in both],ylabel='Win planner guesses − fewest-guesses planner',xlabel='Words both planners solved')
                ax.tick_params(axis='x',labelrotation=90,labelsize=7)
                save(fig,'word_differences',condition,f'Per-word planner differences: budget {budget}',
                     'Below zero favors win planner; above zero favors fewest-guesses planner. Excludes failures; consult heatmap for those.')
        write_table=args.output/f'{label}_paired.csv'
        if pair_rows:
            with write_table.open('w',newline='',encoding='utf-8') as stream:
                writer=csv.DictWriter(stream,fieldnames=list(pair_rows[0])); writer.writeheader(); writer.writerows(pair_rows)
        for (condition,answer),strategies in examples.items():
            if set(strategies)!=set(NAMES): continue
            fig,ax=plt.subplots(figsize=(8,4))
            initial=manifest['conditions'][condition]['size']
            for solver,turns in strategies.items():
                ys=[initial]+[count for _,count in turns]
                ax.plot(range(len(ys)),ys,marker='o',color=COLORS[solver],label=NAMES[solver])
                for i,(guess,count) in enumerate(turns,1):
                    ax.annotate(guess.upper(),(i,count),fontsize=6,xytext=(2,4+list(NAMES).index(solver)*8),textcoords='offset points')
            ax.set(yscale='log',xlabel='Guesses used',ylabel='Remaining candidates (log scale)')
            ax.legend()
            save(fig,'candidate_paths',f'{answer}_{condition}',f'Candidate narrowing: {answer.upper()}, {condition}',
                 'One remaining candidate means identified, not necessarily guessed. These are realized paths, not expected partitions or explanations of risk.')

    # A numerical decision fork verified in saved records; do not generalize a screenshot.
    if 'tricky' in sources:
        folder,_,manifest=sources['tricky']
        condition='L5_N12972_B4'
        if condition in manifest['conditions'] and 'foyer' in manifest['conditions'][condition]['answers']:
            index=manifest['conditions'][condition]['answers'].index('foyer')
            paths=[folder/'games'/f'{condition}_A{index}_R0_{s}.json' for s in ('guesses','win')]
            if all(p.exists() for p in paths):
                a,b=[json.loads(p.read_text(encoding='utf-8'))['turns'][1] for p in paths]
                ga,gb=a['guess'],b['guess']
                same_state=(a['diagnostics']['action_samples'][0]['candidates']==b['diagnostics']['action_samples'][0]['candidates'])
                if same_state and ga!=gb and all(g in a['root_values'] and g in b['root_values'] for g in (ga,gb)):
                    fig,ax=plt.subplots(figsize=(8,3)); ax.axis('off')
                    table=ax.table(cellText=[[g.upper(),f'{-a["root_values"][g]:.3f}',f'{100*b["root_values"][g]:.2f}%'] for g in (ga,gb)],
                                   colLabels=['Next guess','Estimated remaining guesses','Estimated win probability'],loc='center',cellLoc='center')
                    table.auto_set_font_size(False);table.set_fontsize(11);table.scale(1,2)
                    save(fig,'decision_forks','foyer_budget4','FOYER: two objectives, same starting state',
                         'Sampled estimates from the two planners, not true optimal values. Remaining-guess estimates assume random-compatible continuation. Neither metric is inferred from the eventual win.')

    sections=defaultdict(list)
    for card in cards: sections[card['group']].append(card)
    parts=['<!doctype html><html><head><meta charset="utf-8"><title>Wordle research gallery</title>',
           '<style>body{font:16px system-ui;background:#eef2f5;color:#192e3b;max-width:1400px;margin:auto;padding:28px}nav a{margin:8px}section{margin:36px 0}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(390px,1fr));gap:20px}article{background:white;padding:18px;border-radius:10px}img{width:100%;height:310px;object-fit:contain}p{line-height:1.5}a{color:#12668b}</style></head><body>',
           '<h1>Wordle research visual gallery</h1><p>Saved-result approach comparisons. PNG and editable SVG exports. '
           'Successful-only averages exclude losses; timing provenance differs for reused entropy. Charts are descriptive, not significance tests.</p>']
    for warning in warnings: parts.append(f'<p><strong>Notice:</strong> {html.escape(warning)}</p>')
    parts.append('<nav>'+''.join(f'<a href="#{group}">{html.escape(group.replace("_"," "))}</a>' for group in sections)+'</nav>')
    for group,items in sections.items():
        parts.append(f'<section id="{group}"><h2>{html.escape(group.replace("_"," ").title())}</h2><div class="grid">')
        for c in items:
            parts.append(f'<article><h3>{html.escape(c["title"])}</h3><a href="{c["png"]}"><img loading="lazy" src="{c["png"]}" alt="{html.escape(c["title"])}"></a><p>{html.escape(c["explanation"])}</p><a href="{c["png"]}">PNG</a> · <a href="{c["svg"]}">SVG</a></article>')
        parts.append('</div></section>')
    parts.append('</body></html>')
    (args.output/'index.html').write_text('\n'.join(parts),encoding='utf-8')
    (args.output/'catalog.json').write_text(json.dumps(dict(figures=cards,warnings=warnings),indent=2),encoding='utf-8')
    print(f'\nCreated {len(cards)} figures. Open {args.output / "index.html"}',flush=True)


if __name__=='__main__':
    main()
