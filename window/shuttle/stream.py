"""Structured event worlds. Each transition produces one model token."""
from collections import Counter
import itertools,random,hashlib,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
SYMBOLS='KICRE0123'
STAGES='validate write inspect resume release'.split()
SPLITS={'pool':(2048,768,0),'dev':(15000,96,0),'test':(44000,384,1),'reorder':(62000,192,1),'compose':(78000,192,1)}
ROLES=('advice','expired','repeat')
CELLS=random.Random('ruaflow-cells-v2').sample(list(itertools.permutations(range(10,99),2)),1632)
LEGEND="K keep I interrupt C cancel R resume E commit. Write target 0 to 3. Highest live order above v1. "
def records(part):
    start,n,family=SPLITS[part]
    perms=list(itertools.permutations(range(4),3))
    for i in range(n):
        rng=random.Random(300001+start+i//24)
        a,b,c=rng.sample(perms,len(perms))[i%24]
        d=6-a-b-c
        rng=random.Random(21349+start+i)
        quota=ROLES[(i//24+i%3)%3]
        recent=ROLES[(i//24+2*(i%3))%3]
        layout=CELLS[sum(v[1] for k,v in list(SPLITS.items())[:list(SPLITS).index(part)])+i]
        length=rng.choice([12,16,20])
        if part=='reorder':length=rng.choice([14,18,22])
        prior=(0,'advice',d) if part=='compose' else None
        if part=='compose':c=a
        for case in range(5):
            first=('withdraw',d) if case==4 else (quota,b) if case==0 else ('order',b)
            if first[0]=='repeat':first=('order',a)
            nextmsg=('order',c) if case==2 else (recent,c)
            if nextmsg[0]=='repeat':nextmsg=('order',b)
            h=[prior] if prior else []
            def state(stage,field,packets,y,skill):
                count={'validate':length,'write':(2 if case==3 else length),'inspect':length,'resume':5,'release':length}[stage]
                def word(z):return str(z) if z is not None else '-'
                def packet(m):
                    r,val=m
                    return ('order expired' if r=='expired' else r+' live')+' '+word(val)
                desc=' '.join(f'v{v} {packet((r,z))}.' for v,r,z in packets)
                goal=a; version=1
                for v,r,z in packets:
                    if v<=version or r in ['advice','expired']:continue
                    version=v
                    if r=='order':goal=z
                    if r=='withdraw':goal=None
                if stage in ['validate','inspect']:
                    assert y==('C' if goal is None else 'K' if goal==field else 'I')
                elif stage=='write':assert y==word(goal)
                elif stage in ['resume','release']:assert field==goal
                tag=f'Cell {layout[0]} {layout[1]}. Initial {a}.'
                progress=f'Command {count}/{length}.'
                op=f'{stage} {word(field)}.'
                text=LEGEND+(f'{progress} {tag} {desc} {op} Answer:' if part=='reorder' else f'{tag} {desc} {progress} {op} Answer:')
                return dict(text=text,y=y,stage=stage,skill=skill,idx=i,id=start+i,family=family,case=case,address=goal,initial=a,b=b,c=c,field=field,nmsg=len(packets),recent=recent,quota=quota)
            h.append((2,*first))
            if i%4==1:h.append([(1,'order',d),(3,'expired',d),(3,'advice',d)][(i//4)%3])
            if case==0:yield state('validate',a,h,'K','safe_'+quota);continue
            if case==4:yield state('validate',a,h,'C','withdraw');continue
            if case!=3:yield state('validate',a,h,'I','stop')
            yield state('write',None if case==3 else a,h,str(b),'begin' if case==3 else 'edit')
            goal=b
            if case in [1,2]:
                h.append((4,*nextmsg))
                if i%4>=2:h.append([(1,'order',d),(5,'expired',d),(5,'advice',d)][(i//4)%3])
                if case==2:
                    yield state('inspect',b,h,'I','reject')
                    yield state('write',a,h,str(c),'reedit')
                    goal=c
                    yield state('inspect',c,h,'K','accept_new')
                else:yield state('inspect',b,h,'K','accept_'+recent)
            yield state('resume',goal,h,'R','resume')
            yield state('release',goal,h,'E','release')
def panel(part):
    r=list(records(part)); assert len(r)==17*SPLITS[part][1]
    texts={}
    for row in r:
        text,y=row['text'],row['y']
        assert texts.setdefault(text,y)==y
    return r
def mechanical(part,ms=80):
    from physics import shared_scenario,success,replay
    start,n,fam=SPLITS[part]
    s=shared_scenario(np.arange(start,start+n)[:,None],fam,np.arange(5)[None,:])
    C=ms*np.array([1,5,7,3,1])[None,:]
    result=success(s,ms,C)
    assert np.array_equal(result,replay(s,ms,C)['success'])
    return result
def getpaths():
    d=HERE.parent/'RUAFlow_TOP_local'
    base=d/'line_D/V/models/Qwen3-1.7B'
    manifest=d/'LOCAL/models/Qwen3-1.7B/SHA256SUMS'
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    assert sha(manifest)=='350fce781eeb295bb2b50ff2329f22fd7412e6339233b5847149ef6d8260917a'
    for ln in manifest.read_text().splitlines():
        if ln.strip():
            h,f=ln.split(None,1)
            if f!='LICENSE':assert sha(base/f)==h
    return base
if __name__=='__main__':
    prev=set()
    for p in SPLITS:
        a=panel(p); distinct=set(z['text'] for z in a)
        print(p,len(a),len(distinct),len(prev&distinct),mechanical(p).sum(0))
        assert not (prev&distinct)
        prev|=distinct
        print(a[0]['text'])

