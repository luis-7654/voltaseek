"""Recompute the Dec 21 V100 comparison using only recorded counters."""
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open() as f:
        return {r['label']: r for r in map(json.loads, f)}


def summarize(records, arm, case):
    runs = [records[f'{arm}{rep}-{case}'] for rep in (1, 2)]
    n = len(runs[0]['clients'])
    requests = [r for d in runs for r in d['requests']]
    # Each client reports the same elapsed time for shared rounds. Pool
    # numerator and denominator across slots to obtain the per-slot rate.
    if n > 1:
        steps = [s for d in runs for s in d['steps'] if s['users'] == n]
        rounds = sum(s['rounds'] for s in steps)
        ms = sum(s['total_ms'] for s in steps)
        committed = sum(s['committed'] for s in steps)
        accepted = sum(s['accepted'] for s in steps)
        offered = sum(s['offered'] for s in steps)
        predicted = sum(s['predicted'] for s in steps)
        rows = sum(s['verify_rows'] for s in steps) / rounds
    else:
        rounds = sum(r['anatomy']['rounds'] for r in requests)
        ms = sum(r['ms'] for r in requests)
        committed = sum(r['gen'] for r in requests)
        accepted = sum(r['kept'] for r in requests)
        offered = sum(r['offered'] for r in requests)
        predicted = None
        rows = None
    return dict(mean_tps=mean(r['tps'] for r in requests),
                per_run=[mean(r['tps'] for r in d['requests']) for d in runs],
                ms_round=ms / rounds, accepted_round=accepted / rounds,
                accepted_per_offer=accepted / offered if offered else None,
                accepted_per_prediction=accepted / predicted if predicted else None,
                output_round=committed / rounds, rows_round=rows,
                pooled_tps=1000 * committed / ms)


def signature(data):
    return [(c['output'], c['lp'], c['count'])
            for c in sorted(data['clients'], key=lambda x: x['client'])]


def main():
    records = read('runs.jsonl')
    compared = [(v, records['old-' + k.removeprefix('off-')] if k.startswith('off-')
                 else records['off-' + k.rsplit('-', 1)[1]])
                for k, v in records.items()
                if k.startswith(('off-', 'p-')) and not k.endswith('-warm')]
    print('Greedy groups matching text, top-five logprobs and counts',
          sum(signature(a) == signature(b) for a, b in compared), '/', len(compared))
    for case in ('solo', 'pair', 'triple', 'edit'):
        for arm in 'ABCD':
            print(case, arm, json.dumps(summarize(records, arm, case)))
    for k, v in records.items():
        if k.endswith('-edit'):
            c = v['clients'][0]
            print(k, 'complete edit', c['edit_exact'], 'output fingerprint', c['output'])
    if (HERE / 'release.jsonl').is_file():
        release = read('release.jsonl')
        ref = signature(release['prior-triple'])
        for arm in ('prior', 'off', 'selected'):
            for n, case in enumerate(('solo', 'pair', 'triple'), 1):
                key = arm + '-' + case
                print(key, 'matches corresponding control', signature(release[key]) == ref[:n])
        records.update(release)
    for k, v in records.items():
        if k.endswith('-stagger'):
            clients = sorted(v['clients'], key=lambda c: c['client'])
            print(k, 'last input', max(r['read'] for r in v['requests']),
                  'first token ms', clients[-1]['ttft_ms'],
                  'peer max gap ms', [c['gap_max_ms'] for c in clients[:2]],
                  'shared rounds', max((s['rounds'] for s in v['steps'] if s['users'] == 3), default=0))
            steps = [s for s in v['steps'] if s['users'] == 3]
            if not steps:
                continue
            # The engine records each shared step once per slot, and only
            # one slow event per group. Use a single slot for elapsed time.
            rounds, ms = steps[0]['rounds'], steps[0]['total_ms']
            slow = [s for s in v['slow'] if s['users'] == 3]
            sums = {field: sum(s[field] for s in slow)
                    for field in ('step_ms', 'draft_ms', 'verify_ms', 'engram_ms')}
            print(k, 'ms/round', ms / rounds,
                  'simultaneous tok/s per user', 1000 * mean(s['committed'] for s in steps) / ms,
                  'rows/round per user', mean(s['verify_rows'] for s in steps) / rounds,
                  'slow rounds', len(slow), sums)
            if len(slow) < rounds:
                print(k, 'remaining ms/round', (ms - sums['step_ms']) / (rounds - len(slow)))


if __name__ == '__main__':
    main()
