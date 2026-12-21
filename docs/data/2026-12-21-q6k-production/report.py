"""Summarize synthetic Q6_K_R runs recorded by the three-slot bridge probe."""
import json
import statistics as stat
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLITS = ('solo', 'pair', 'triple')
PARTS = ('proj_qakv', 'proj_qb', 'out_oa', 'out_ob')


def stats(rows):
    n = len(rows[0]['clients'])
    assert all(len(d['requests']) == len(d['clients']) == n for d in rows)
    reqs = [r for d in rows for r in d['requests']]
    ttft = [c['ttft_ms'] for d in rows for c in d['clients']]
    # Count one sample per shared step, even though it appears in every slot's counters.
    if n > 1:
        units = []
        for d in rows:
            steps = [x for x in d['steps'] if x['users'] == n]
            assert len(steps) == n and len({x['slot'] for x in steps}) == n
            assert len({(x['rounds'], x['total_ms']) for x in steps}) == 1
            rounds, ms = steps[0]['rounds'], steps[0]['total_ms']
            units.append((rounds, ms, sum(x['committed'] for x in steps) / n,
                          sum(x['accepted'] for x in steps), sum(x['offered'] for x in steps)))
    else:
        # Match the previous DSpark report. Solo includes the initial token and any final truncation.
        units = [(r['gen'] - r['kept'], r['ms'], r['gen'], r['kept'], r['offered']) for r in reqs]
    rounds, ms, tokens, accepted, offered = map(sum, zip(*units))
    intervals = [[x / 5 for x in w.values()] for d in rows for w in d['windows'] if len(w) == n]
    rates = [x for interval in intervals for x in interval]
    out = dict(round_ms=ms / rounds, tokens_per_round=tokens / rounds,
               acceptance_pct=100 * accepted / offered, tps_per_user=1000 * tokens / ms,
               ttft_ms=stat.median(ttft), intervals=len(intervals),
               all_at_40=sum(min(w) >= 40 for w in intervals))
    if rates:
        out.update(slowest=min(rates), mean_slot=stat.mean(rates), total=stat.mean(map(sum, intervals)))
    return {k: round(v, 3) for k, v in out.items()}


def prefill(items):
    requests = [r for d in items for r in d['requests']]
    tokens = sum(r['read'] for r in requests)
    read_ms = sum(r['read_ms'] for r in requests)
    first = [c['ttft_ms'] for d in items for c in d['clients']]
    return dict(tokens=tokens, reused=sum(r["reused"] for r in requests), read_ms=read_ms, read_tps=round(tokens * 1000 / read_ms, 2) if read_ms else None,
                ttft_ms=stat.median(first), last_ms=max(first))


def trace(run):
    times = []
    for line in run['trace']:
        row = dict(p.split('=', 1) for p in line.split() if '=' in p)
        if row.get('rows') != '6+6' or not all(k in row for k in PARTS):
            continue
        times.append([sum(float(row[k].split(':')[i]) for k in PARTS) for i in (0, 2, 3)])
    if not times:
        return dict(samples=0)
    return dict(samples=len(times), median_ms=[round(stat.median(v), 4) for v in zip(*times)])


def records(filename, count):
    data = [json.loads(line) for line in (HERE / filename).read_text().splitlines()]
    runs = {d['label']: d for d in data}
    assert len(data) == len(runs) == count, filename
    for label, d in runs.items():
        assert [c['client'] for c in d['clients']] == list(range(len(d['requests']))), label
        for request in d['requests']:
            assert request['prompt'] == request['read'] + request['reused'], label
            assert request['gen'] > 0 and request['anatomy'], label
    return runs


def main():
    runs = records('runs.jsonl', 70)
    initial = records('attempt1.jsonl', 10)
    partial = records('attempt2.jsonl', 29)
    previous = {}
    for task, counts in [('pp', [1]), ('solo', [96]), ('pair', [96]*2), ('triple', [96]*3)]:
        def signature(arm, table=runs):
            clients = table[f'{arm}-{task}']['clients']
            assert [c['count'] for c in clients] == counts, (arm, task)
            return [(c['count'], c['output'], c['lp']) for c in clients]

        changed = [i for i, (a, b) in enumerate(zip(signature('old', initial), signature('off', initial))) if a != b]
        print('First attempt', task, 'clients with any difference', changed)
        assert signature('old') == signature('off', initial) == signature('old', partial)
        if task in SPLITS:
            for index, result in enumerate(signature('old')):
                assert previous.setdefault(index, result) == result, (task, index)
        for arm in ('off', 'planes', 'warp', 'both'):
            assert signature('old') == signature(arm), (arm, task)
            if (arm, task) != ('both', 'triple'):
                assert signature('old', partial) == signature(arm, partial), ('partial', arm, task)
        print(task, 'matched after restart, counts', [x[0] for x in signature('old')])
    for case in (*SPLITS, 'cold', 'follow', 'many'):
        for rep in (1, 2):
            a, b = [runs[f'{arm}{rep}-{case}'] for arm in ('a', 'b')]
            if case in SPLITS:
                for d in (a, b):
                    assert all(s['full'] == 1 for s in d['steps'])
                    assert len(d['requests']) == SPLITS.index(case) + 1
                    size = dict(solo=224, pair=256, triple=288)[case]
                    assert all(r['gen'] == size for r in d['requests'])
            if case == 'many':
                assert len(a['requests']) == len(b['requests']) == 3
        calc = stats if case in SPLITS else prefill
        for arm in ('a', 'b'):
            group = [runs[f'{arm}{rep}-{case}'] for rep in (1, 2)]
            print(case, arm, calc(group), 'repeats', [calc([x])['round_ms' if case in SPLITS else 'ttft_ms'] for x in group])
        if case in SPLITS:
            for arm in ('a', 'b'):
                for rep in (1, 2):
                    row = runs[f'{arm}{rep}-{case}']
                    print(row['label'], stats([row]))
    for case in ('cold', 'follow'):
        for arm in ('a', 'b'):
            items = [runs[f'{arm}{rep}-{case}'] for rep in (3, 4)]
            print('Prefill only', case, arm, prefill(items))
    for arm in ('baseline', 'candidate'):
        label = f'{arm}-trace'
        result = trace(runs[label])
        assert result['samples'] == 13
        print(label, result)
    for label in ('final-code', 'final-think'):
        print(label, stats([runs[label]]))


if __name__ == '__main__':
    main()
