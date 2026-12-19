#!/usr/bin/env python3
"""Mean GPU step-trace sections per run and mode, from `ds4: gpu_trace` lines (TLLX_LIVE_gpu_trace=<n>).

Input: one file with a line "### <engine log name>" before each run's gpu_trace lines, e.g.
  for f in w1-261219-1422-*-engine.log; do echo "### $f"; grep "ds4: gpu_trace " "$f"; done > traces.txt
Output (stdout, CSV): run, mode (capture / replay), steps, then per section the mean of its first field, the head
rank's sync-window ms (sync_ms = the whole window; attn_* sum to attn; proj_* / out_* are Q6_K details inside attn).
gpu_trace_summary.csv in this folder is: python3 tracesum.py traces.txt
"""
import sys, re, collections, statistics as st
SECS=["embed","attn","route","experts","wait","combine","tp","residual","head","gap","outside"]
runs=collections.OrderedDict(); cur=None
for line in open(sys.argv[1]):
    if line.startswith('### '):
        cur=line[4:].strip().replace('w1-261219-1422-','').replace('-engine.log',''); runs[cur]=collections.defaultdict(list); continue
    body=line.split('ds4: gpu_trace ',1)[1].split()
    f=dict(x.split('=',1) for x in body if '=' in x)
    if 'sync_ms' not in f: continue
    row={'sync_ms':float(f['sync_ms'])}
    for k,v in f.items():
        if '/' in v: row[k]=float(v.split('/')[0])
        elif ':' in v: row[k]=float(v.split(':')[0])
    runs[cur][f['mode']].append(row)
keys=None; out=[]
for r,modes in runs.items():
    for m,rows in modes.items():
        ks=[k for k in rows[0] if all(k in x for x in rows)]
        keys=keys or ks
        out.append((r,m,len(rows),{k:st.mean(x[k] for x in rows) for k in ks}))
cols=['sync_ms']+[k for k in out[0][3] if k!='sync_ms']
allc=[]
for c in cols+[k for o in out for k in o[3]]:
    if c not in allc: allc.append(c)
print('run,mode,steps,'+','.join(allc))
for r,m,n,d in out:
    print(f'{r},{m},{n},'+','.join(f'{d[c]:.4f}' if c in d else '' for c in allc))
