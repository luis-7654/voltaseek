"""Rebuild the pooled metrics, comparisons and plot inputs with Python 3.10+."""
import csv
import gzip
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows_for(rows, labels, cases):
    return [r for r in rows if r['label'] in labels and r['case'] in cases]


def timing(r):
    n = len(r['ids'])
    if n == 1:
        q, = r['requests']
        return q['ms'], q['gen'], q['rounds']
    steps = [s for s in r['steps'] if s['users'] == n]
    # One record for each slot, repeating the common wall clock and round count.
    if len(steps) != n or len({(s['total_ms'], s['rounds']) for s in steps}) != 1:
        return None
    return steps[0]['total_ms'], sum(s['committed'] for s in steps) / n, steps[0]['rounds']


def summary(rows):
    times = list(filter(None, map(timing, rows)))
    ms, tokens, rounds = map(sum, zip(*times)) if times else (0, 0, 0)
    reads = [q for r in rows for q in r['requests']]
    ttft = [c['ttft_ms'] for r in rows for c in r['clients'] if c['ttft_ms'] is not None]
    new = sum(q['prompt'] - q['reused'] for q in reads)
    read_ms = sum(q['read_ms'] for q in reads)
    return dict(passes=len({r['label'] for r in rows}), groups=len(rows), timed=len(times),
                tok_s=1000 * tokens / ms if ms else None, ms_round=ms / rounds if rounds else None,
                tok_round=tokens / rounds if rounds else None, new_tokens=new,
                read_tok_s=1000 * new / read_ms if read_ms and all(q['reused'] == 0 for q in reads) else None,
                mean_ttft_ms=statistics.mean(ttft) if ttft else None,
                median_ttft_ms=statistics.median(ttft) if ttft else None)


def arm(label):
    m = re.fullmatch(r'(x|xl|pf|pb|eg|sc|rm|un|qc|k[12])\d\d-(.+)', label)
    if m:
        return m.groups()
    if label in ('prod1', 'prod2', 'basis1', 'basis2'):
        return 'base', 'W14' if label.startswith('prod') else 'W16' if label == 'basis1' else 'startup'
    if label in ('b2-xl', 'b2-lk', 'b2-edit'):
        return 'stress', label
    return None


def breakdown(rows):
    by_arm = defaultdict(list)
    for r in rows:
        key = arm(r['label'])
        if not key:
            continue
        case = r['case']
        if case == 'kurz':
            case += '-' + re.sub(r'\d+$', '', r['ids'][0])
        elif case == 'lk':
            case += '-' + r['ids'][0]
        by_arm[(*key, case)].append(r)
    return {k: summary(v) for k, v in sorted(by_arm.items())}


def verify(rows):
    records = {}
    for label in ('ref1', 'ref2', 'w16a', 'w16b'):
        sample = rows_for(rows, {label}, {'probe'})
        assert len(sample) == 5 and all(q['swaps'] == q['room_experts'] == 0 and q['gen'] == 48
                                        for r in sample for q in r['requests'])
        clients = {c['id']: c for r in sample for c in r['clients']}
        assert len(clients) == 8 and all(c['n_lp'] == 48 and c['top'] == 5 and c['done']
                                         and c['finish'] == 'length' for c in clients.values())
        records[label] = clients
    for a, b in [('ref1', 'ref2'), ('ref1', 'w16a'), ('ref1', 'w16b'), ('w16a', 'w16b')]:
        assert records[a].keys() == records[b].keys()
        same = {k: sum(c[k] == records[b][i][k] for i, c in records[a].items())
                for k in ('spec', 'out', 'tk', 'lp')}
        assert same['spec'] == 8
        yield dict(before=a, after=b, answers=8, **same)


def checks(rows):
    tasks = [r for r in rows if r['label'] == 'kombi2.auf' and 'i' in r]
    total, = [r for r in rows if r.get('summe')]
    correct = sum(t['richtig'] for t in tasks)
    assert len({t['i'] for t in tasks}) == len(tasks) == total['n'] == 24
    assert correct == total['richtig'] and sum(t['tokens'] for t in tasks) == total['tokens']
    yield dict(test='verifiable', cases=len(tasks), passed=correct, capped=total['abgeschnitten'])
    edits = [c for r in rows if r['label'] == 'b2-edit' for c in r['clients']]
    assert len(edits) == 3
    yield dict(test='exact edit', cases=len(edits), passed=sum(c['exact'] for c in edits),
               capped=sum(c['finish'] == 'length' for c in edits))


def verify_timing_inputs(rows):
    def clients(label):
        return [c for r in rows if r['label'] == label for c in r['clients']]

    candidate = clients('basis1')
    for label in ('prod1', 'prod2'):
        baseline = clients(label)
        assert len(baseline) == len(candidate) == 34
        assert all(c['finish'] == 'length' and c['done'] for c in baseline + candidate)
        assert [c['spec'] for c in baseline] == [c['spec'] for c in candidate]
        yield dict(before=label, after='basis1', inputs=len(baseline),
                   same_output=sum(a['out'] == b['out'] for a, b in zip(baseline, candidate)))


def metrics(row):
    if row['case'] == 'pp':
        return row['clients'][0]['ttft_ms'], row['requests'][0]['read_ms']
    ms, tokens, rounds = timing(row)
    return ms / rounds, ms / tokens


def screen(rows):
    # Descriptive only. The bit check already ruled out a rollout.
    for series, arms in [('pb', ['dup', 'ttftjoin']), ('eg', ['egcut', 'idma0']),
                         ('sc', ['q6cap', 'gpu0pub', 'stealfix', 'idmahw', 'actcopy0'])]:
        labels = sorted({r['label'] for r in rows if r['label'].startswith(series)})
        cases = {'pp'} if series == 'pb' else {'p2', 't3'}
        for name in arms:
            samples = []
            control = None
            for label in labels:
                if label.endswith('-B'):
                    control = label
                if not label.endswith('-' + name):
                    continue
                a = rows_for(rows, {control}, cases)
                b = rows_for(rows, {label}, cases)
                assert len(a) == len(b) == (10 if series == 'pb' else 8)
                delta = []
                for x, y in zip(a, b):
                    assert x['ids'] == y['ids'] and x['case'] == y['case']
                    assert [c['spec'] for c in x['clients']] == [c['spec'] for c in y['clients']]
                    delta.append([100 * (l - r) / l for l, r in zip(metrics(x), metrics(y))])
                samples.append(delta)
            if not samples:
                continue
            assert len(samples) == 2
            # One paired observation per group, averaging each group's two repetitions.
            obs = [(x[0] + y[0]) / 2 for x, y in zip(*samples)]
            rng = random.Random(138)
            draws = sorted(statistics.fmean(rng.choices(obs, k=len(obs))) for _ in range(3000))
            means = [[statistics.fmean(col) for col in zip(*s)] for s in samples]
            yield dict(series=series, arm=name, groups=len(obs), primary_1=means[0][0], primary_2=means[1][0],
                       primary_mean=statistics.fmean(obs), lo=draws[74], hi=draws[2924],
                       secondary_1=means[0][1], secondary_2=means[1][1])


def write_csv(name, entries):
    entries = list(entries)
    with (HERE / name).open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=entries[0], lineterminator='\n')
        out.writeheader()
        for row in entries:
            out.writerow({k: round(v, 4) if type(v) is float else v for k, v in row.items()})


def chart(name, title, subtitle, before, after, data):
    spec = dict(title=title, kind='2× V100', subtitle=subtitle, before=before, after=after,
                lower_is_better=False, unit=' tok/s', decimals=1, rows=data)
    (HERE / name).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    with gzip.open(HERE / 'groups.jsonl.gz', 'rt') as f:
        groups = [json.loads(line) for line in f]
    assert sum('case' in r for r in groups) == 1020
    clients = [c for r in groups for c in r.get('clients', [])]
    assert len(clients) == 1863 and all(c['done'] for c in clients)
    stats = breakdown(groups)
    write_csv('checks.csv', checks(groups))
    write_csv('timing-inputs.csv', verify_timing_inputs(groups))
    write_csv('pooled.csv', (dict(series=s, arm=a, workload=k, **values) for (s, a, k), values in stats.items()))
    write_csv('parity.csv', verify(groups))
    write_csv('screen.csv', screen(groups))
    chart('comparison.json', 'Decode before the switch trials',
          '96-token cap · per active user · W16 failed the bit comparison',
          'W14 production, two passes', 'W16 candidate, one pass',
          [[label, stats['base', 'W14', k]['tok_s'], stats['base', 'W16', k]['tok_s']]
           for label, k in [('Solo code', 'kurz-code'), ('Solo reasoning', 'kurz-think'),
                            ('Two users, each', 'p2'), ('Three users, each', 't3')]])
    chart('indexer.json', 'Decode with a cached 99K prefix',
          'Two passes per setting · per active user · output lengths vary',
          'W16 control', 'W16 wide indexer',
          [[label, stats['x', 'B', k]['tok_s'], stats['x', 'idxwide', k]['tok_s']]
           for label, k in [('Solo code', 'lk-lk0'), ('Solo reasoning', 'lk-lk1'), ('Two users, each', 'lk2')]])
