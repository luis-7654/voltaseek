import json,sys,statistics as st,csv
from collections import defaultdict
def summarize(rows):
 for row in rows:
  n=len(row['ids'])
  by=defaultdict(list)
  for step in row['steps']:
   if step['users']==n:by[int(step['slot'])].append(step)
  req=row['requests']
  def metric(key):
   return sum(r[key] for r in req)
  rates=[1000*r['gen']/max(1,r['ms']) for r in req]
  ttft=[c['ttft_ms'] for c in row['clients'] if c.get('ttft_ms') is not None]
  result=dict(label=row['label'],case=row['case'],first=row['ids'][0],clients=n,matched=len(by),
    prompt=metric('prompt'),reuse=metric('reused'),read_ms=metric('read_ms'),ttft=st.median(ttft) if ttft else '',
    max_gap=max(c['gap_max'] for c in row['clients']),request_min=min(rates),request_median=st.median(rates))
  full=[]
  for group in by.values():
   s=lambda k:sum(x[k] for x in group)
   if s('total_ms')>0 and s('rounds')>0:
    full.append([s('committed')*1000/s('total_ms'),s('rounds'),s('total_ms')/s('rounds'),s('accepted')/s('rounds'),s('verify_rows')/s('rounds'),s('committed')/s('rounds')])
  for i,key in enumerate(('rate','rounds','ms_round','accepted_round','rows_round','out_round')):
   result[key]=st.mean(x[i] for x in full) if len(full)==n else ''
  result['min_slot']=min(x[0] for x in full) if len(full)==n else ''
  yield {k:round(v,3) if isinstance(v,float) else v for k,v in result.items()}
if __name__=='__main__':
 w=None
 for path in sys.argv[1:]:
  with open(path) as f:
   for row in summarize(map(json.loads,f)):
    if w is None:
     w=csv.DictWriter(sys.stdout,fieldnames=row,delimiter='\t')
     w.writeheader()
    w.writerow(row)
