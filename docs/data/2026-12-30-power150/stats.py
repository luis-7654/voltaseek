"""Recompute the aggregate table from sanitized request counters. Requires NumPy."""
import csv
from pathlib import Path
import numpy as np
from collections import defaultdict

root = Path(__file__).parent
pairs = defaultdict(dict)
for row in csv.DictReader((root/'runs.csv').open()):
    key = row['id']
    cap = int(row['watts'])
    assert cap not in pairs[key]
    pairs[key][cap] = {k:float(v) if k not in ('id','kind','fingerprint','finish') else v for k,v in row.items()}

def metrics(r):
    return [r[k] for k in ('rounds','output','kept','offered','ms','read_ms','ttft_s','wall_s','total_J','gpu0_J','gpu1_J','cpu_lane_ms','draft_ms','input','measured_s')]

def ratios(data):
    n,out,kept,off,dec,pp,ttft,wall,e,g0,g1,cpu,draft,inp,duration=data.T
    return np.array([dec/n,1000*out/dec,out/n,kept/n,off/n,kept/np.maximum(off,1),cpu/n,draft/n,1000*inp/np.maximum(pp,1),ttft,wall,e,g0+g1,(g0+g1)/duration,e/duration,out/wall]).T

for label in ['short','python','reason','rewrite','other','cold']:
    group=[]
    for p in pairs.values():
        assert sorted(p)==[150,250]
        a,b=p[250],p[150]
        if a['cached']!=b['cached'] or a['input']!=b['input']:
            continue
        if a['kind']==label or label=='short' and a['kind'] in ('python','reason','rewrite') or label=='other' and a['kind'] in ('python','rewrite'):
            group.append([a,b])
    if not group:
        continue
    print(label,len(group),'pairs, same fingerprint',sum(a['fingerprint']==b['fingerprint'] for a,b in group))
    d=np.array([[metrics(a),metrics(b)] for a,b in group])
    d[:,:,11:13]*=d[:,:,:1]
    d=np.nan_to_num(d)
    raw=ratios(d.sum(0))
    idx=np.random.default_rng(42).integers(len(d),size=(10000,len(d)))
    bs=d[idx].sum(1)
    first,second=[ratios(bs[:,i]) for i in [0,1]]
    delta=100*(second/np.maximum(first,1e-10)-1)
    for name,x,y,(l,h) in zip('ms_round tok_s out_round kept_round offered_round acceptance cpu_ms draft_ms prefill_tok_s TTFT_s wall_s total_J gpu_J gpu_W sum_W end_tok_s'.split(),*raw,np.percentile(delta,[2.5,97.5],axis=0).T):
        print(f'{name:14} {x:9.3f} {y:9.3f} {100*(y/max(x,1e-10)-1):+6.2f}% [{l:+5.1f}, {h:+5.1f}]')
    for num,x in enumerate((first,second)):
        print('arm', [250,150][num], 'median/p90 ms/round',np.percentile(d[:,num,4]/np.maximum(d[:,num,0],1),[50,90]),'weighted CI',np.percentile(x[:,0],[2.5,97.5]),'median TTFT',np.median(d[:,num,6]))
