"""Extra table for the message breakdown displayed in Sec. 5.5."""
from speed import *
import csv
out=[]
data=list(csv.DictReader((ROOT/'routes.csv').open()))
rt=routes()
for width in ('80','88','96'):
 for arm in ('h1','h0'):
  for mode in ['expired','advice','repeat']:
   inputs=[x for x in data if x['width']==width and x['arm']==arm and rt[int(x['route'])]['mode']==mode]
   out.append(dict(width=width,arm=arm,mode=mode,count=len(inputs),**{k:sum(int(o[k]) for o in inputs) for k in ['h0c','h0c_keep','h0b','h0c_success','all8']}))
with (ROOT/'messages.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
for w in ('80','88','96'):
 for arm in ('h1','h0'):
  l=[x for x in out if x['arm']==arm and x['width']==w]
  assert sum(r['h0c'] for r in l[:2])==[0,502][arm=='h0']
  assert sum(r['count'] for r in l[:2])==753
  assert sum(r['all8'] for r in l)==[240,572][arm=='h0']
  print(w,arm,[sum(r[q] for r in l) for q in ['h0c','h0c_keep','h0b','h0c_success','all8']])

