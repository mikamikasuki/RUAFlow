"""Recompute the schedule values on frozen decisions. No model or GPU required."""
from pathlib import Path
import numpy as np,csv,json
root=Path(__file__).resolve().parent
def cells():
 for k in range(12,29,4):
  for a in [.015,.035]:
   for x in range(2,47,4):
    pm=np.zeros(80)
    pm[[k-1,39,79-k]]=np.array([x,100-2*x,x])/100
    yield k,a,x,pm
laws=list(cells())
a=np.array([l[1]for l in laws])[:,None];pm=np.stack([l[3] for l in laws]);j=np.arange(80)
complete=pm*(1-a)**(j+1)
change=a*(1-a)**j*(1-np.c_[np.zeros(len(laws)),pm.cumsum(1)[:,:-1]])
p=.25+.75*(1-4*a/3)**(np.arange(81)+7)
def solve(policy=None):
    n,m=120,81
    v=np.zeros((n,m))
    r=np.zeros_like(v);r[:,0]=p[:,0]
    margin=np.zeros((n,80))
    for h in range(1,81):
        hold=(1-a[:,0])*r[:,h-1]+a[:,0]*v[:,h-1]
        margin[:,h-1]=hold-p[:,h]
        r[:,h]=np.where(hold>p[:,h] if policy is None else policy[:,h-1],hold,p[:,h])
        v[:,h]=(complete[:,:h]*r[:,:h][:,::-1]+change[:,:h]*v[:,:h][:,::-1]).sum(1)
    return margin,v[:,-1]
adv,dp=solve()
y=adv>0
def forward(z):
    reach=np.zeros_like(p);start=np.zeros_like(p);start[:,80]=1
    win=np.zeros(120)
    for h in range(80,0,-1):
        v=reach[:,h]*z[:,h-1]
        reach[:,h-1]+=(1-a[:,0])*v;start[:,h-1]+=a[:,0]*v
        win+=reach[:,h]*(~z[:,h-1])*p[:,h]
        reach[:,:h]+=start[:,h,None]*complete[:,:h][:,::-1]
        start[:,:h]+=start[:,h,None]*change[:,:h][:,::-1]
    win+=p[:,0]*reach[:,0]
    assert abs(dp-(reach[:,1:]*np.abs(adv)*(z!=y)).sum(1)-win).max()<1e-12
    return win
I,J=np.triu_indices(12,1)
def pairs(pred):
    return pred.reshape(10,12,80)[:,I],pred.reshape(10,12,80)[:,J]
u,v=pairs(y);flip=u!=v
assert flip.sum()==8230 and abs(dp.mean()-.38954)<.00001
def evaluate(z):
    z=z.reshape(120,80)
    m,n=pairs(z)
    alt=z.reshape(10,12,80)
    val=solve(z)[1]
    assert np.max(abs(val-forward(z)))<1e-12
    cross=np.array([solve(np.roll(alt,i,axis=1).reshape(z.shape))[1] for i in range(12)])
    return dict(correct=(z==y).sum(),right=(flip&(m==u)&(n==v)).sum(),reverse=(flip&(m!=u)&(n!=v)).sum(),stable=((~flip)&(m==u)&(n==v)).sum(),accuracy=(z==y).mean()*100,delivery=100*val.mean(),independent=100*cross.mean(),gain_pp=100*(val.mean()-cross.mean()))
outputs=[]
for file in sorted(root.glob('pred_*.npz')):
    _,rep,width=file.stem.split('_')
    for seed,vals in np.load(file).items():
        row=dict(rep=rep,width=width,seed=seed,**evaluate(vals));outputs.append(row)
        if width=='80':print(rep,seed,' '.join(str(round(v,5)) for v in list(row.values())[3:]),flush=True)
if outputs:
 with open(root/'summary.csv','w',newline='') as fp:
    w=csv.DictWriter(fp,list(outputs[0]));w.writeheader();w.writerows(outputs)
 for s in ['1951','2423','3613','0','trained']:
    arows=[r for r in outputs if r['width']=='80' and (r['seed']==s or (s=='trained' and r['seed']!='0'))]
    print('mean',s,len(arows),np.array([list(x.values())[3:] for x in arows]).mean(0).round(6))
 print('fixed 40',evaluate(np.tile(j>=40,(120,1))))
 print('optimal',dp.mean())
from math import comb
P=y.reshape(5,2,12,80).astype(float)
f=np.arange(2,47,4)/100.
def hist_bound(n):
    acc=0
    for m in range(n+1):
        w=comb(n,m)*(2*f)**m*(1-2*f)**(n-m)
        yes=(P*w[None,None,:,None]).sum(2)
        no=w.sum()-yes
        if m==0:yes,no=yes.sum(0),no.sum(0)
        acc+=np.maximum(yes,no).sum()
    return acc/9600
assert np.maximum(P.sum(2),12-P.sum(2)).sum()==8568
print('Bayes classification 0,16 durations',hist_bound(0),hist_bound(16))

