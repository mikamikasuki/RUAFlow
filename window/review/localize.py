"""Locate the change in the all-eight outcome by history and installed address."""
from history import *
from held import prompts
def check(width):
    from collections import defaultdict
    raw=setup();text=prompts()
    rows=list(csv.DictReader((HERE/f'pred{width}.csv').open()))
    m=st.mechanical(TAG,80)
    g=np.array([vs.answer(vs.parse(t,TAG))[0] for t in text]).reshape(COUNT,2,7)
    tab=defaultdict(dict)
    at=np.array([[r['initial'],r['b'],r['c'],6-r['initial']-r['b']-r['c']] for r in raw[::17]])
    assert (np.sort(at,axis=1)==np.arange(4)).all()
    for row in rows:
        p=np.array(list(row['pred'])).reshape(COUNT,2,7)
        good=p==g
        inspect=np.take_along_axis(good[:,:,:4],at[:,None,:],axis=2)
        after=good[:,:,4:].all(2)
        delivered=m[:,2]&inspect.all((1,2))&after.all(1)
        tab[row['arm']][row['seed']]=(inspect,after,delivered)
    scores=[]
    for arm in ARMS:
        if len(tab[arm])!=7:continue
        inspect,after,delivered=[np.concatenate(z) for z in zip(*tab[arm].values())]
        scores.append(dict(arm=arm,width=width,**{f'h{h}_{x}':inspect[:,h,j].sum() for h in range(2) for j,x in enumerate('abcd')},all8=delivered.sum()))
        print(scores[-1])
    if len(tab['foil'])==len(tab['change'])==7:
        f0,f1=[np.stack([t[2] for t in tab[z].values()]) for z in ['foil','change']]
        print('foil only vs change only', (f0&~f1).sum(),(f1&~f0).sum())
        for ix,method in enumerate(['foil','change']):
            g0=np.stack([t[0] for t in tab[method].values()])
            other=[f1&~f0,f0&~f1][ix]
            print(method,'failed h0 reject among losses',(~g0[:,:,0,[0,2,3]].all(-1)&other).sum())
    return scores
if __name__=='__main__':
    rows=[]
    for width in (80,88,96):
        if (HERE/f'pred{width}.csv').exists():rows.extend(check(width))
    csvout(HERE/'location.csv',rows)
