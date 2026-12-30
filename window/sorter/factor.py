"""Generalization of separately trained factors to their unseen conjunction."""
from stream import *
from verify_stream import parse,answer
from study import SEEDS,key
from corners import extra,design
import csv
import functools
STEPS=192
RATE=0.00025
N=192
START=112000
LEVELS=('neither','history','return','both')
ARMS=('warm','repeat','separate')
def transform(r,mode,training):
    # mode 0 identity / 1 prepend v0 advice / 2 return to initial / 3 both.
    old=mode&1; back=mode&2
    assert not(training and mode==3)
    a,b,c=map(str,(r['initial'],r['b'],r['c']))
    d=str(6-int(a)-int(b)-int(c))
    v=parse(r['text'],'test')
    t=r['text']
    if old:
        t=t.replace(f'Initial {a}. ',f'Initial {a}. v0 advice live {d}. ')
    if back:
        if training:
            # Identify the initial field with C. All supervised digit targets stay fixed.
            t=t.replace(f'Initial {a}.',f'Initial {c}.').replace(f'v2 order live {a}.',f'v2 order live {c}.')
            if v.field==a:t=t.replace(f'{v.stage} {a}. Answer:',f'{v.stage} {c}. Answer:')
        else:
            # At test hold initial address fixed and redirect the later packet to A.
            for version,kind,payload in v.packets:
                if version==4 and payload==c:t=t.replace(f'v4 {kind} {c}.',f'v4 {kind} {a}.')
            if v.field==c:t=t.replace(f'{v.stage} {c}. Answer:',f'{v.stage} {a}. Answer:')
    new=parse(t,'test')
    y,g=answer(new)
    if training or not back:assert y==r['y']
    if back and r['skill']=='reedit':assert new.initial==y
    if back and r['skill']=='reject':assert y=='I' and new.field==b
    if back and r['skill']=='accept_new':assert new.initial==new.field and y=='K'
    return t,y
@functools.lru_cache(None)
def training():
    return panel('pool')+extra('pool')
def lessons(seed,arm):
    rr=training()
    idx=design(dict(weight=mechanical('pool')),'square',STEPS*32,seed+10993)[0]
    block=np.random.default_rng(seed+227).permutation(768)%3
    if arm=='repeat':block*=0
    obs=[transform(rr[j],int(block[rr[j]['idx']]),True) for j in idx]
    return obs,idx,block
@functools.lru_cache(None)
def fresh():
    if 'fresh' not in SPLITS:
        full=set(itertools.permutations(range(10,99),2))
        CELLS.extend(random.Random('matched-return-v2').sample(sorted(full-set(CELLS)),N))
        SPLITS['fresh']=(START,N,1)
    rr=panel('fresh')
    obs=[transform(r,mode,False) for mode in range(4) for r in rr]
    return obs
def audit():
    test=fresh()
    def code(t):return t.split('Cell ')[1].split('.')[0]
    alltest={code(t) for t,y in test}
    assert len(alltest)==N
    assert all(code(t['text']) not in alltest for p in SPLITS if p!='fresh' for t in panel(p))
    assigned={}
    for t,y in test:assert assigned.setdefault(t,y)==y
    print('independent',len(test),len(assigned),mechanical('fresh').sum(0),mechanical('fresh').all(1).sum())
    for s in SEEDS:
        x,a,_=lessons(s,'repeat')
        z,b,block=lessons(s,'separate')
        assert np.array_equal(a,b) and [q[1] for q in x]==[q[1] for q in z]
        assert np.bincount(block).tolist()==[256]*3
        for t,y in x+z:assert assigned.setdefault(t,y)==y
        print(s,np.bincount([block[training()[j]['idx']] for j in b]).tolist())
def count():
    test=fresh()
    raw=list(csv.DictReader(open(HERE/'factor_trials.csv')))
    assert len(raw)==9
    y=np.array([q[1] for q in test]).reshape(4,N,17)
    w=mechanical('fresh')
    table={}
    for r in raw:
        z=(np.array(list(r['pred'])).reshape(4,N,17)==y)
        hit=np.stack([p.all(-1) for p in np.split(z,[1,6,13,16],axis=-1)],axis=-1)
        table[r['arm'],int(r['seed'])]=hit&w[None]
    rng=np.random.default_rng(601277)
    idx=rng.integers(0,N,(10000,N))
    out=[]
    for j,name in enumerate(LEVELS):
        full={m:np.stack([table[m,s][j] for s in SEEDS]) for m in ARMS}
        delta=full['separate'].all(-1).astype(int)-full['repeat'].all(-1).astype(int)
        low,high=np.percentile(delta.mean(0)[idx].mean(1)*100,[2.5,97.5])
        for m,v in full.items():
            out.append(dict(setting=name,arm=m,joint=int(v.sum()),both=int(v.all(-1).sum()),
                   **dict(zip('keep one two early cancel'.split(),v.sum((0,1)).tolist())),
                   seed_counts=' '.join(map(str,v.all(-1).sum(1))),diff=round(delta.mean()*100,3),low=round(low,3),high=round(high,3)))
    with open(HERE/'factor_counts.csv','w',newline='') as f:
        writer=csv.DictWriter(f,out[0].keys());writer.writeheader();writer.writerows(out)
    for r in out: print(r['setting'],r['arm'],r['seed_counts'],r['joint'],r['two'],r['diff'],r['low'],r['high'])
if __name__=='__main__':
    audit()
    if (HERE/'factor_trials.csv').is_file():count()
