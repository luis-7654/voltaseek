"""Summarize profile C, retaining only steps with the requested concurrency."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "engine/tools/window"))
from trace import DETAILS, PARTS, SECTIONS, parse_line


def read(name):
    with (HERE / name).open() as f:
        return list(map(json.loads, f))


def clients(step):
    mode = step['mode']
    return 3 if mode.startswith('triple-') else 2 if mode.startswith('pair-') else 1


def overview(d):
    n = len(d['clients'])
    req = d['requests']
    if n == 1:
        rounds = req[0]['anatomy']['rounds']
        elapsed, tokens, accepted = req[0]['ms'], req[0]['gen'], req[0]['kept']
    else:
        multi = [s for s in d['steps'] if s['users'] == n]
        assert len(multi) == n and len({s['rounds'] for s in multi}) == 1
        rounds = multi[0]['rounds']
        elapsed, tokens, accepted = (mean(s[k] for s in multi) for k in ('total_ms', 'committed', 'accepted'))
    cpu = [r['anatomy']['cpu_lane_ms'] for r in req]
    return dict(rounds=rounds, ms=elapsed/rounds, kept=accepted/rounds,
                output=tokens/rounds, tps=1000*tokens/elapsed,
                cpu=cpu, reused=[r['reused'] for r in req],
                gap=max(c['gap_max_ms'] for c in d['clients']))


def sections(records):
    sync = sum(r['sync_ms'] for r in records)
    for r in records:
        assert len(r['sec']) == len(SECTIONS)
        assert abs(sum(r['sec'].values()) - r['sync_ms']) < 0.01
        if r['split'] == 'ok':
            assert abs(sum(r['part'][k] for k in PARTS) - r['sec']['attn']) < 0.01
    parts = [r for r in records if r['split'] == 'ok']
    return dict(count=len(records), modes=dict(Counter(r['mode'] for r in records)),
                avg_sync=sync/len(records), splits=len(parts),
                pct={k: 100*sum(r['sec'][k] for r in records)/sync for k in SECTIONS},
                sync_ms={k: mean(r['sec'][k] for r in records) for k in SECTIONS},
                rank_ms={k: [mean(r[g][k] for r in records) for g in ('r0','r1')] for k in SECTIONS},
                attn_ms={k: mean(r['part'][k] for r in parts) for k in PARTS+DETAILS} if parts else {})


def report():
    runs = {d['label']: d for d in read('runs.jsonl')}
    assert len(runs) == 12 and not any(r['lost'] for r in runs.values())
    assert not runs['check-restored']['trace'] and not runs['check-restored']['host']
    out = {}
    for n in (1, 2, 3):
        h = runs[f'host-{n}']
        parsed = [dict(re.findall(r'(\w+)=([0-9.]+)', s.split('|')[0])) for s in h['host']]
        counts = {k: sum(int(row[k]) for row in parsed) for k in ['cap', 'rep', 'pf', 'eager', 'evict']}
        out[h['label']] = dict(**overview(h), host_counts=counts)
        for task in ('think', 'code'):
            d = runs[f'trace-{n}-{task}']
            steps = [parse_line(s) for s in d['trace']]
            group = [s for s in steps if clients(s) == n]
            values = overview(d)
            assert values['rounds'] == len(group)
            out[d['label']] = dict(**values, **sections(group), other=len(steps)-len(group))
    return out


if __name__ == '__main__':
    print(json.dumps(report(), indent=2))
