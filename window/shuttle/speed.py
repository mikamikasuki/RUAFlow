"""Shuttle speed controller. Command supervision and analytic zone-entry physics."""
import os, itertools, random, hashlib, math, json, csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SEEDS=[61031,61032,61033]
SPEED=[.35,.65,.95,1.25]
ALPH='KICRE0123'
GLOSS="K keep I interrupt C cancel R resume E commit. Write speed gear 0 to 3. Obey latest live order. "
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def basepath():
    d=ROOT.parents[2]/'RUAFlow_TOP_local'
    base=Path(os.environ.get('QWEN_BASE',d/'line_D/V/models/Qwen3-1.7B'))
    mf=ROOT/'base.sha256'
    assert sha(mf)=='350fce781eeb295bb2b50ff2329f22fd7412e6339233b5847149ef6d8260917a'
    for line in mf.read_text().splitlines():
        if line.strip():
            h,f=line.split(None,1)
            if f!='LICENSE':assert sha(base/f)==h
    return base
def routes():
    rng=random.Random(270529)
    tags=rng.sample(list(itertools.product(range(10,99),repeat=2)),1152)
    routes=[]
    for j in range(48):
        perm=list(itertools.permutations(range(4)));rng.shuffle(perm)
        for a,b,c,d in perm:
            i=len(routes)
            routes.append(dict(i=i,tag=tags[i],a=a,b=b,c=c,d=d,
                               acc=rng.uniform(.8,2.2),distance=rng.uniform(.45,1.9),
                               length=rng.choice([12,16,20]),mode=rng.choice(['advice','expired','repeat'])))
    return routes
def feasible(r,g,calls):
    u,v=SPEED[r['a']],SPEED[g]
    return .080*calls*u + abs(v*v-u*u)/(2*r['acc'])<=r['distance']
def row(r,h,op,x,first='order'):
    a,b,c,d=[r[k] for k in 'abcd']
    g=b if first=='order' else (None if first=='withdraw' else a)
    def pkt(role,gear):
        return ('order expired' if role=='expired' else role+' live')+' '+str(gear)+'.'
    txt='v2 '+pkt(first,b)
    if h is not None:
        role='order' if h==1 else r['mode']
        val=c
        if role=='repeat':role,val='order',b
        if role=='order':g=val
        txt+=' v3 '+pkt(role,val)
    if op in ['validate','inspect']:y='C' if g is None else ('K' if x==g else 'I')
    elif op=='write':y=str(g)
    else:
        assert x==g
        y={'resume':'R','release':'E'}[op]
    q=r['length']
    n=5 if op=='resume' else q
    tag='Track %d %d. Initial %d.'%(*r['tag'],a)
    prompt=GLOSS+f'{tag} {txt} Command {n}/{q}. {op} {x}. Answer:'
    return (prompt,y)
def panel(r):
    a,b,c,d=[r[k] for k in 'abcd']
    def R(h,op,f):return row(r,h,op,f)
    out=[R(0,'inspect',b),R(1,'inspect',b),R(0,'inspect',d),R(1,'inspect',d),R(1,'inspect',c),
         row(r,None,'validate',a,'advice'),R(None,'validate',a),
         R(None,'write',a),R(1,'write',a),
         R(None,'write','-'),row(r,None,'validate',a,'withdraw'),
         R(0,'resume',b),R(0,'release',b),R(1,'resume',c),R(1,'release',c),
         R(None,'resume',b),R(None,'release',b)]
    assert ''.join(x[1] for x in out[:5])=='KIIIK'
    return out
def held(r):
    out=[]
    for h in [0,1]:
        g=r['bc'[h]]
        out.extend(row(r,h,'inspect',i) for i in range(4))
        out.extend([row(r,h,'write',r['a']),row(r,h,'resume',g),row(r,h,'release',g)])
    return out
def schedule(train,seed,arm):
    gen=np.random.default_rng(seed+190)
    good=np.array([r['i'] for r in train if all(feasible(r,r[k],7) for k in 'bc')])
    def draw(n):return gen.choice(good,(384,n))*17
    def block(cols,n):return (draw(n)[:,:,None]+np.array(cols)).reshape(384,-1)
    return np.concatenate([block([0,1,3 if arm=='h1' else 2,4],3),block([5,6],3),block([7,8],3),block([9,10],1),block([11,12],1),block([13,14],1),block([15,16],1)],axis=1)
def prepare():
    rt=routes()
    train=[p for r in rt[:768] for p in panel(r)]
    test=[p for r in rt[768:] for p in held(r)]
    assert len(set(r['tag'] for r in rt))==1152
    assert len(dict(train))==len(train) and len(dict(test))==len(test)
    assert not set(dict(train)).intersection(dict(test))
    info=dict(routes=digest(rt),pool=digest(train),test=digest(test),seeds=SEEDS,schedules={})
    for seed in SEEDS:
        a,b=(schedule(rt[:768],seed,m) for m in ['h1','h0'])
        assert a.shape==b.shape==(384,32) and (a!=b).sum()==1152
        assert all(train[i][1]==train[j][1] for i,j in zip(a.flat,b.flat))
        assert all(i//17==j//17 and i%17==3 and j%17==2 for i,j in zip(a.flat,b.flat) if i!=j)
        info['schedules'][str(seed)]=[digest(v.tolist()) for v in [a,b]]
    return train,test,info
if __name__=='__main__':
    tr,te,info=prepare()
    info['files']={f:sha(ROOT/f) for f in ['plan.txt','speed.py','fit.py','engine.py','decoder.py','stream.py','base.sha256']}
    lock=ROOT/'lock.json'
    if lock.exists():assert json.loads(lock.read_text())==info
    else:lock.write_text(json.dumps(info,indent=2))
    print(len(tr),len(te),sha(lock))

