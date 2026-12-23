"""summary.py: the tables of README.md from rows/*.txt (ds4_rows_few_test --bench, a file a run and core) and calls/*.txt
(ds4_lane_flow_bench, a file a run). Writes comparison.json for docs/pr-charts/render.py."""
import glob, json, os, re, statistics as S
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = {19: 'IQ1_S', 16: 'IQ2_XXS', 17: 'IQ2_XS', 22: 'IQ2_S'}
rows = {}
for f in sorted(glob.glob('rows/*.txt')):
    for l in open(f):
        m = re.search(r'type +(\d+), (\d) tokens: gate / up ([\d.]+) -> ([\d.]+).*down ([\d.]+) -> ([\d.]+)', l)
        if m: rows.setdefault((int(m[2]), int(m[1])), []).append([float(x) for x in m.groups()[2:]])
print('| Type | Tokens | Gate / up ns a block | Change (range) | Down ns a block | Change (range) |\n|---|---:|---:|---:|---:|---:|')
for (n, t), v in sorted(rows.items(), key=lambda x: (x[0][0], list(NAME).index(x[0][1]))):
    c = []
    for a in (0, 2):
        d = [100 * (r[a + 1] / r[a] - 1) for r in v]
        c.append(f'{S.median(r[a] for r in v):.1f} → {S.median(r[a+1] for r in v):.1f} | {S.median(d):+.1f} % ({min(d):+.0f} to {max(d):+.0f})')
    print(f'| {NAME[t]} | {n} | {c[0]} | {c[1]} |')
calls, arms = {}, None
for f in sorted(glob.glob('calls/*.txt')):
    for l in open(f):
        if l.startswith('experts'): arms = l.split()[1:]
        m = re.match(r'\s+(\d+)\s', l)
        if m and arms:
            for a, us in zip(arms, re.findall(r'(\d+) +[+-][\d.]+% \(\d+\)', l)): calls.setdefault(int(m[1]), {}).setdefault(a, []).append(float(us))
print('\n| Experts a call | ' + ' | '.join(arms) + ' |\n|---:|' + '---:|' * len(arms))
for e, v in sorted(calls.items()):
    b = S.mean(v['wave'])
    print(f'| {e} | ' + ' | '.join(f'{S.mean(v[a]):.0f} µs' + ('' if a == 'wave' else f' ({100 * (S.mean(v[a]) / b - 1):+.1f} %)') for a in arms) + ' |')
if calls:
    n = len(next(iter(calls.values()))['wave'])
    json.dump(dict(title='CPU-lane call, one token an expert', kind='2 × E5-2680 v4, 7 threads', subtitle=f'Median µs a call, {n} runs · synthetic weights · same bits',
                   before='Production rows and bands', after='All three switches', unit=' µs', decimals=0, lower_is_better=True,
                   rows=[[f'{e} expert' + 's' * (e > 1), S.mean(v['wave']), S.mean(v['tail+q+one'])] for e, v in sorted(calls.items())]),
              open('comparison.json', 'w'), indent=2)
