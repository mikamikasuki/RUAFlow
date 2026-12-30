"""Counterfactual proposal completion. Fixed schedules and semantic checks."""
from stream import *
from verify_stream import answer,parse
import re
ARMS=['square','foil','triplet']
def revise(row,field,part):
    t=re.sub(r'inspect \d\.',f'inspect {field}.',row['text'])
    out=dict(row,text=t,field=field)
    out['y']=answer(parse(t,part))[0]
    return out
def extra(part):
    rows=panel(part)
    out=[]
    for r in rows[3::17]:
        b,c,a=r['b'],r['c'],r['initial']
        d=6-a-b-c if c!=a else int(parse(r['text'],part).packets[0][2])
        assert len({b,c,d})==3
        out.extend([revise(r,j,part) for j in (c,d)])
    assert all(z['y']=='I' for z in out)
    return out
def design(pool,method,count,seed):
    assert method in ARMS and count%32==0
    rng=np.random.default_rng(seed+190)
    w=pool['weight']
    if hasattr(w,'cpu'):w=w.cpu().numpy()
    w=w.astype(bool)
    n=len(w)
    def sample(required,k):
        return rng.choice(np.flatnonzero(w[:,required].all(1)),(count//32,k))
    def pair(positions,required,k):
        return (17*sample(required,k)[:,:,None]+np.array(positions)).reshape(count//32,-1)
    layouts=sample([1,2],3)
    x=17*layouts
    z=17*n+2*layouts+int(method=='foil')
    if method=='triplet':z=x+8
    section=np.stack((x+3,x+8,z,x+10),axis=2).reshape(-1,12)
    result=np.concatenate((section,pair([0,1],[0,1],3),pair([2,9],[1,2],3),
              pair([13,16],[3,4],1),pair([4,5],[1],1),pair([11,12],[2],1),
              pair([14,15],[3],1)),axis=1)
    assert result.shape==(count//32,32)
    return result.ravel(),np.zeros(count//2,dtype=bool)
def audit():
    w=mechanical('pool')
    rr=panel('pool')+extra('pool')
    s=np.array([r['text'] for r in rr],dtype=object)
    y=np.array([r['y'] for r in rr])
    assert len(set(s.tolist()))==len(set([z['text'] for z in panel('pool')]))+2*len(w)
    for seed in [1951,2423,3613]:
        x,f,t=[design(dict(weight=w),m,384*32,seed)[0] for m in ARMS]
        assert np.all(y[x]==y[f]) and np.all(y[f]==y[t])
        assert (x!=f).sum()==(x!=t).sum()==3*384
        for a,b in zip(s[x[x!=f]],s[f[x!=f]]):
            assert re.sub('inspect [0-3]','inspect ?',a)==re.sub('inspect [0-3]','inspect ?',b)
        assert all(''.join(sample[:12])=='KIIK'*3 for sample in y[x].reshape(-1,32))
    print('Matched labels, same dialogue and one-field change in 3/32. Triplet repeats the middle interruption.')
if __name__=='__main__':audit()
