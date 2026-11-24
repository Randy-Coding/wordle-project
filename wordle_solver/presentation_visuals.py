"""Three presentation figures from summary CSVs; no games read or solvers run."""
import argparse
import csv
import html
import json
from pathlib import Path


NAMES = {'information': 'Planned information', 'guesses': 'Fewest guesses',
         'win': 'Win probability', 'entropy': 'Greedy information'}
COLORS = {'information': '#c87924', 'guesses': '#9467a2',
          'win': '#24865c', 'entropy': '#287ca1'}


def load_rows(folder):
    with (folder / 'summary.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        for key in ('length', 'size', 'budget', 'games', 'distinct_answers'):
            row[key] = int(row[key])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budget-data', type=Path, default=Path('output/followup_100'))
    parser.add_argument('--planned-data', type=Path, default=Path('output/planned_information_v2'))
    parser.add_argument('--output', type=Path, default=Path('output/presentation_visuals'))
    parser.add_argument('--budget', type=int, default=6, help='Budget held fixed for dictionary comparison')
    parser.add_argument('--size', type=int, default=12972, help='Dictionary size held fixed for budget comparison')
    args = parser.parse_args()
    planned = args.planned_data / 'followup_100'
    for folder in (args.budget_data, planned):
        if not (folder / 'summary.csv').exists():
            parser.error(f'Missing {folder / "summary.csv"}; transfer/extract the completed results first')
    base_manifest = json.loads((args.budget_data / 'manifest.json').read_text(encoding='utf-8'))
    info_manifest = json.loads((planned / 'manifest.json').read_text(encoding='utf-8'))
    if info_manifest.get('objective_version') != 2:
        parser.error('Expected corrected planned-information objective version 2')
    for manifest in (base_manifest, info_manifest):
        for key, expected in (('depth', 1), ('rollouts', 100), ('action_limit', 100)):
            if manifest['settings'].get(key) != expected:
                parser.error(f'Expected {key}={expected}')
    if base_manifest['conditions'] != info_manifest['conditions']:
        parser.error('The datasets have different answer schedules, dictionaries, or openers')
    rows = load_rows(args.budget_data) + load_rows(planned)
    indexed = {}
    for row in rows:
        if row['solver'] not in NAMES:
            continue
        key = (row['condition'], row['solver'])
        expected = len(base_manifest['conditions'][row['condition']]['answers'])
        if key in indexed or row['games'] != expected or row['distinct_answers'] != expected:
            parser.error(f'Duplicate/incomplete condition: {key}')
        indexed[key] = row
    for condition in base_manifest['conditions']:
        if any((condition, solver) not in indexed for solver in NAMES):
            parser.error(f'Missing strategy results for {condition}')
    rows = list(indexed.values())
    selected = [r for r in rows if r['length'] == 5 and r['budget'] == args.budget]
    budget_rows = [r for r in rows if r['length'] == 5 and r['size'] == args.size]
    if not selected or not budget_rows:
        parser.error('Requested fixed budget/dictionary size is absent from the results')
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        parser.error('Install requirements-visuals.txt first')
    plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                         'axes.spines.right': False, 'svg.fonttype': 'none'})
    args.output.mkdir(parents=True, exist_ok=True)
    cards = []

    def save(fig, stem, title, description):
        fig.suptitle(title, fontsize=18)
        fig.tight_layout(rect=(0, 0, 1, .9))
        for extension in ('png', 'svg'):
            fig.savefig(args.output / f'{stem}.{extension}', dpi=180)
        plt.close(fig)
        cards.append((stem, title, description))
        print(f'Saved {stem}.png and .svg', flush=True)

    from matplotlib.patches import Patch
    from matplotlib.colors import ListedColormap, BoundaryNorm
    rank_colors = ['#217868', '#f0cf75', '#e4a18d']
    rank_cmap = ListedColormap(rank_colors + ['#eeeeee'])
    rank_norm = BoundaryNorm([.5,1.5,2.5,3.5,4.5], rank_cmap.N)

    def ranks(matrix, higher):
        result = [[4]*len(matrix[0]) for _ in matrix]
        for x in range(len(matrix[0])):
            column = [row[x] for row in matrix if row[x]==row[x]]
            for y, row in enumerate(matrix):
                value = row[x]
                if value==value:
                    result[y][x] = 1 + sum(
                        other > value+1e-9 if higher else other < value-1e-9 for other in column)
        return result

    def legend(fig):
        fig.legend(handles=[Patch(facecolor=c, label=label) for c,label in zip(
            rank_colors, ['1st', '2nd', '3rd'])], loc='upper center',
            bbox_to_anchor=(.5,.9), ncol=3, frameon=False)

    sizes = sorted({r['size'] for r in selected})
    fig, axes = plt.subplots(1,3,figsize=(14,5.5))
    comparisons = [next(r for r in selected if r['size']==size and r['solver']==solver)
                   for size in sizes for solver in ('entropy','information')]
    for ax, metric, title in zip(axes, ('solve_rate','mean_guesses_wins','seconds'),
                                ('Solved (%) ↑','Mean guesses among wins ↓','Planning seconds / game ↓')):
        values = [(float(r['total_planning_seconds'])/r['games'] if metric=='seconds' else
                   float(r[metric])*(100 if metric=='solve_rate' else 1)) for r in comparisons]
        colors = []
        for start in range(0,len(values),2):
            colors.extend(ranks([[values[start]],[values[start+1]]],metric=='solve_rate'))
        ax.imshow(colors,cmap=rank_cmap,norm=rank_norm,aspect='auto')
        for y,value in enumerate(values):
            ax.text(0,y,f'{value:.1f}%' if metric=='solve_rate' else f'{value:.2f}',
                    ha='center',va='center',fontsize=19,fontweight='bold',
                    color='white' if colors[y][0]==1 else '#152b3b')
        ax.set(title=title,xticks=[],yticks=range(len(comparisons)),
               yticklabels=[f'{r["size"]:,} words\n{NAMES[r["solver"]]}' for r in comparisons] if ax==axes[0] else ['']*len(comparisons))
        ax.tick_params(length=0,pad=10)
        for boundary in range(2,len(values),2): ax.axhline(boundary-.5,color='white',linewidth=6)
    legend(fig)
    save(fig, '01_greedy_vs_planned', f'Is looking ahead worth it? — {args.budget} guesses',
         'Greedy information versus corrected planned information. The latter also rewards actual completion; '
         'this compares the implemented methods, not a perfectly isolated search-only change. '
         'Greedy timings were reused from the original run; timings are not controlled hardware benchmarks.')

    def trends(data, xkey, stem, title):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        metrics = [('solve_rate', 'Solved (%)', 100),
                   ('mean_guesses_wins', 'Mean guesses among wins', 1)]
        for ax, (metric, ylabel, factor) in zip(axes, metrics):
            ticks = sorted({r[xkey] for r in data})
            matrix = []
            for solver in ('information', 'guesses', 'win'):
                cells = []
                for tick in ticks:
                    row = next(r for r in data if r['solver']==solver and r[xkey]==tick)
                    raw = (float(row['total_planning_seconds']) / row['games']
                           if metric == 'seconds' else row.get(metric))
                    cells.append(float(raw)*factor if raw not in ('', None) else float('nan'))
                matrix.append(cells)
            ranked = ranks(matrix,metric=='solve_rate')
            ax.imshow(ranked,cmap=rank_cmap,norm=rank_norm,aspect='auto')
            for y, cells in enumerate(matrix):
                for x, value in enumerate(cells):
                    dark = ranked[y][x]==1
                    label = '—' if value!=value else f'{value:.1f}%' if metric=='solve_rate' else f'{value:.2f}'
                    ax.text(x,y,label,ha='center',va='center',fontsize=14,
                            fontweight='bold',color='white' if dark else '#152b3b')
            ax.set(title=ylabel, xlabel='Dictionary words' if xkey=='size' else 'Allowed guesses',
                   xticks=range(len(ticks)),xticklabels=[f'{v:,}' for v in ticks],
                   yticks=range(3),yticklabels=[NAMES[s] for s in ('information','guesses','win')] if ax==axes[0] else ['']*3)
            ax.tick_params(length=0,pad=10)
        legend(fig)
        save(fig, stem, title, 'Three planned approaches. Read successful-only guess averages alongside solve rates. '
             'Colors show competition rank within each column (1st, 2nd, 3rd); ties share rank. '
             'Ranking uses unrounded values, so values that round alike may rank differently. '
             'Colors do not measure effect size. '
             'Dictionary-size changes also change word composition.')

    trends(selected, 'size', '02_dictionary_size', f'Change the dictionary — {args.budget} guesses')
    trends(budget_rows, 'budget', '03_guess_budget', f'Change the budget — {args.size:,} words')
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.output / 'source_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    parts = ['<!doctype html><meta charset="utf-8"><title>Presentation visuals</title>',
             '<style>body{font:17px system-ui;max-width:1200px;margin:30px auto;padding:16px}img{width:100%}section{margin:45px 0}p{line-height:1.5}</style>',
             '<h1>Presentation visuals</h1><p>Three figures for the presentation flow. '
             'The opening explanations and live demo do not need additional result charts. '
             'Planned information uses objective v2: information gain plus a completion reward.</p>']
    for stem, title, description in cards:
        parts.append(f'<section><h2>{html.escape(title)}</h2><img src="{stem}.png">'
                     f'<p>{html.escape(description)}</p><a href="{stem}.png">PNG</a> · '
                     f'<a href="{stem}.svg">SVG</a></section>')
    (args.output / 'index.html').write_text('\n'.join(parts), encoding='utf-8')
    print(f'Created three figures. Open {args.output / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
