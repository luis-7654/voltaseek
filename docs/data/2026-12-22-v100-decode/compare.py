"""Reproduce the short V100 comparisons with Python 3, from this directory."""
from collections import defaultdict
import json
from pathlib import Path
import random
from statistics import median


def read(window):
    return [json.loads(line) for line in Path(f'w{window}.jsonl').read_text().splitlines()]


def measure(row):
    q = row['requests']
    n = len(q)
    request_rounds = sum(r['rounds'] for r in q)

    def cost(key):
        return n * sum(r.get(key, 0) * r['rounds'] for r in q) / request_rounds

    if n == 1:
        x = q[0]
        rounds = request_rounds
        ms, tokens, accepted, offered = x['ms'], x['gen'], x['kept'], x['offered']
        rows = 6 * rounds  # nominal width for the short solo tests, only used for filtering
    else:
        shared = [s for s in row['steps'] if s['users'] == n]
        if not shared:
            return None

        def total(key):
            return sum(s[key] for s in shared)

        # The same clock and round count are recorded once per active slot.
        rounds, ms = total('rounds') / n, total('total_ms') / n
        tokens, accepted, offered = total('committed'), total('accepted'), total('offered')
        rows = total('verify_rows')
    return dict(tokens=tokens, ms=ms, rounds=rounds, accepted=accepted, offered=offered,
                lane=cost('cpu_lane_ms') * rounds / rows, engram=cost('engram_ms') / 2,
                cpu=rounds * sum(r['cpu_experts'] for r in q) / sum(r['experts'] for r in q))


def compare(window, before, after, n, prefix='', screen=False):
    pairs = defaultdict(lambda: defaultdict(list))
    for row in read(window):
        arm, _, rep = row['label'].rpartition('-')
        rep = rep.removeprefix('s') if window == 103 else rep
        if arm not in (before, after) or not rep.isdigit() or len(row['ids']) != n:
            continue
        if row['case'] == 'lang' or not row['ids'][0].startswith(prefix):
            continue
        result = measure(row)
        if result:
            pairs[tuple(row['ids'])][arm].append(result)
    if screen:
        for arms in pairs.values():
            limit = 1.4 * median(x['lane'] for runs in arms.values() for x in runs)
            for arm, runs in arms.items():
                arms[arm] = [x for x in runs if x['lane'] <= limit and x['engram'] <= 25]
    keys = [k for k in pairs if pairs[k][before] and pairs[k][after]]

    def stats(arm, groups):
        rows = [x for key in groups for x in pairs[key][arm]]

        def total(key):
            return sum(x[key] for x in rows)

        r = total('rounds')
        return (total('tokens') * 1000 / total('ms'), total('ms') / r, total('tokens') / r,
                total('accepted') / r, total('accepted') / total('offered'), 100 * total('cpu') / r)

    a, b = [stats(arm, keys) for arm in (before, after)]
    rng = random.Random(1)
    draws = [[rng.choice(keys) for _ in keys] for _ in range(2000)]
    changes = sorted(100 * (stats(after, k)[0] / stats(before, k)[0] - 1) for k in draws)
    print(window, before, after, n, prefix, 'screened' if screen else 'all',
          f'{len(keys)} groups, {100*(b[0]/a[0]-1):+.1f}% [{changes[50]:+.1f}, {changes[1950]:+.1f}]')
    for s in (a, b):
        print('  ', ' '.join(f'{v:6.2f}' for v in s))
    return a[0], b[0]


if __name__ == '__main__':
    print('  total tok/s, ms/round, emitted/round, accepted/round, accepted/offered, CPU %')
    for w, a, b, users in [(103, 'heute', 'eins', [1, 2, 3]), (103, 'eins', 'klein', [1, 2, 3]),
                            (104, 'ohne', 'raum', [2, 3])]:
        for n in users:
            compare(w, a, b, n, screen=True)
            if w == 104:
                compare(w, a, b, n)
    chart = []
    for label, p in [('All eight prompts', ''), ('Python', 'code'), ('Reasoning', 'think')]:
        chart.append([label, *compare(105, 'raum', 'beide', 1, p)])
    spec = dict(title='Solo decode on two V100s', kind='Measured', before='CUDA graphs', after='Direct launches',
                subtitle='Four passes per mode · 96 tokens per prompt · prompt memory holds experts',
                unit=' tok/s', decimals=1, lower_is_better=False, rows=chart)
    Path('comparison.json').write_text(json.dumps(spec, indent=2) + '\n')
