"""Check the grid comparison law and report peak sensitivity separately for each frozen fit."""
from history import *
from physics import shared_scenario
def evalgrid():
    pred=list(csv.DictReader((HERE/'pred80.csv').open()))
    test=setup()
    g=np.array([r['b'] for r in test[::17]]), np.array([r['c'] for r in test[::17]])
    gold=np.stack(g,1); names=[]; uv=[]
    for row in pred:
        if row['arm']!='square':continue
        x=np.array(list(row['pred'])).reshape(COUNT,2,7)
        I,J=np.indices(gold.shape)
        good=(x[I,J,gold]=='K')&(x[:,:,5]=='R')&(x[:,:,6]=='E')
        repaired=good & (x[I,J,gold[:,::-1]]=='I') & (x[:,:,4]==gold.astype(str))
        uv.append([good.mean(),repaired.mean()]);names.append(int(row['seed']))
    uv=np.array(uv)
    records=[];design=list(csv.DictReader((OLD/'endpoint_curve.csv').open()))
    for f in (0,1):
        s,l=np.array([[int(z['short']),int(z['long'])] for z in design if int(z['family'])==f]).T
        c=s-l
        assert np.all(np.diff(l)<=0)
        i,j=np.triu_indices(len(l),1)
        for num in range(1,1000):
            merit=np.minimum(num*l,(1000-num)*c)
            assert ((merit[j]>merit[i])==((c[j]>c[i])&(num*l[j]>(1000-num)*c[i]))).all()
        sc=shared_scenario(np.arange(6700000,6831072),f,1)
        sa,la=[1-np.searchsorted(np.sort(np.minimum(sc['last_interrupt_ms'],sc['last_commit_ms']//n)),np.arange(201))/len(sc['last_commit_ms']) for n in [5,7]]
        for row in csv.DictReader((HERE/'weighted.csv').open()):
            if int(row['profile'])!=f:continue
            predt=int(row['prediction']);r=float(row['invalid'])
            gains=.5*np.minimum(r*la,(1-r)*(sa-la))-(1-r)*(1-uv[:,:1])*sa-r*(1-uv[:,1:])*la
            assert gains.mean(0).argmax()==predt and abs(gains.mean(0)[predt]*100-float(row['gain_pp']))<1e-9
            print(f,r,predt,gains.argmax(1).tolist(),np.round(gains[:,predt]*100,2))
            for seed,z in zip(names,gains):
                records.append(dict(profile=f,r=r,seed=seed,predicted=predt,peak=int(z.argmax()),gain_pp=z[predt]*100,regret_pp=(z.max()-z[predt])*100))
    csvout(HERE/'seedpeaks.csv',records)
    print('exact count',sum(z['predicted']==z['peak'] for z in records),'max ms',max(abs(z['predicted']-z['peak']) for z in records),'worst pp',max(z['regret_pp'] for z in records))
if __name__=='__main__':evalgrid()
