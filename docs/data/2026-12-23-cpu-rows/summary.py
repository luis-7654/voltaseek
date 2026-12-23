"""summary.py: the tables of README.md from rows/hold.txt (hold.sh) and calls/*.txt (ds4_lane_flow_bench, a file a run).
Writes comparison.json for docs/pr-charts/render.py."""
import glob, json, os, re, statistics as S
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = {16: 'IQ2_XXS', 17: 'IQ2_XS', 22: 'IQ2_S'}
rows = {}
for l in open('rows/hold.txt'):
    m = re.match(r'(\w+) hold type (\d+) tokens (\d) on (\d): gate / up ([\d.]+) down ([\d.]+)', l)
    if m: rows.setdefault((int(m[3]), int(m[2]), m[1]), {}).setdefault(int(m[4]), []).append((float(m[5]), float(m[6])))
print('| Type | Tokens | Core | Gate / up ns a block | Change | Down ns a block | Change |\n|---|---:|---|---:|---:|---:|---:|')
for (n, t, k), v in sorted(rows.items(), key=lambda x: (x[0][0], list(NAME).index(x[0][1]), x[0][2])):
    g = [S.median(x[i] for x in v[on]) for i in (0, 1) for on in (0, 1)]
    print(f"| {NAME[t]} | {n} | {'alone' if k == 'allein' else 'shared'} | {g[0]:.1f} → {g[1]:.1f} | {100 * (g[1] / g[0] - 1):+.0f} % | {g[2]:.1f} → {g[3]:.1f} | {100 * (g[3] / g[2] - 1):+.0f} % |")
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
n = lambda t, k, i, on: S.median(x[i] for x in rows[1, t, k][on])
json.dump(dict(title='CPU rows, one token', kind='E5-2680 v4', subtitle='Median ns a block of 256 weights · gate / up · same bits', before='Production', after='TLLX_LIVE_rows_few', unit=' ns', decimals=1,
               lower_is_better=True, rows=[[f"{NAME[t]}, core {'alone' if k == 'allein' else 'shared'}", n(t, k, 0, 0), n(t, k, 0, 1)] for t in NAME for k in ('allein', 'paar')]), open('comparison.json', 'w'), indent=2)
