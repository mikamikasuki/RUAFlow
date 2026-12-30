"""Independent checks of the saved policy decisions and finite-history bound."""
from pathlib import Path
import numpy as np, csv
from math import comb, fsum
from renewal import cases,one
home=Path(__file__).resolve().parent
files=[list(csv.DictReader(open(home/'summary.csv')))][0]
results=list(cases())
truth=(np.array([r[-1] for r in results])>0).reshape(10,12,80)
def group(n):
    # Enumerate counts of short, medium and long durations separately.
    bags={}
    for i,(k,a,x,_,_,_,_,adv) in enumerate(results):
        p=x/100
        for i1 in range(n+1):
            for i2 in range(n-i1+1):
                mid=n-i1-i2
                w=comb(n,i1)*comb(n-i1,i2)*p**(i1+i2)*(1-2*p)**mid
                z=(k if (i1+i2) else None,a,i1,i2)
                counts=bags.setdefault(z,np.zeros((2,80)))
                counts[0]+=w*(adv<=0);counts[1]+=w*(adv>0)
    assert abs(fsum(m.sum() for m in bags.values())-9600)<1e-8
    return fsum(m.max(0).sum() for m in bags.values())/9600
assert np.isclose(group(0),.8527083333333333) and np.isclose(group(16),.9686494854048665)
assert len(files)==20
pooled=np.zeros(4)
for r in files:
    file=home/('pred_'+r['rep']+'_'+r['width']+'.npz')
    v=np.load(file)[r['seed']].reshape(10,12,80)
    matches=truth==v
    change=truth[:,:,None]!=truth[:,None]
    good=matches[:,:,None]&matches[:,None]
    bad=(~matches[:,:,None])&(~matches[:,None])
    check=[matches.sum(),(change&good).sum()//2,(change&bad).sum()//2,((~change)&good).sum()//2-matches.sum()//2]
    check[3]=(((~change)&good).sum()-matches.sum())//2
    assert check==[int(r[k]) for k in ('correct','right','reverse','stable')]
    if r['width']=='80' and r['seed']!='0':
        pooled+=check
        assert float(r['gain_pp'])>0
    val=[]
    for ix,(k,a,x,f,U,R,p,adv) in enumerate(results):
        val.append(one(a,f,p,v.reshape(120,80)[ix])[1])
    assert abs(100*np.mean(val)-float(r['delivery']))<1e-9
assert pooled.tolist()==[79157,35173,387,371186]
print('Checked all 20 prediction arrays, all pairs, forward values, independent count enumeration and pooled totals.')
