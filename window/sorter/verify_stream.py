"""CPU-only audit. No model loading. Run with python -B verify_stream.py."""
from collections import Counter, defaultdict
from functools import lru_cache
from typing import NamedTuple
import json
import re
import numpy as np
if __package__:
    from . import physics, stream
else:
    import physics, stream

PARTS = dict(pool=(2048,768,0), dev=(15000,96,0), test=(44000,384,1),
             reorder=(62000,192,1), compose=(78000,192,1))
PATHS = ('validate', 'validate write inspect resume release',
         'validate write inspect write inspect resume release',
         'write resume release', 'validate')
CALLS = (1,5,7,3,1)
PREFIX = 'K keep I interrupt C cancel R resume E commit. Write target 0 to 3. Highest live order above v1. '
PACKET = r'v([0-5]) (order live|order expired|advice live|withdraw live) ([0-3])\. '
TAG = r'Cell ([1-9]\d) ([1-9]\d)\. Initial ([0-3])\. ((?:' + PACKET.replace('(', '(?:') + ')+)'
COUNT = r'Command (\d+)/(\d+)\. '
TAIL = r'(validate|write|inspect|resume|release) ([-0-3])\. Answer:'


class View(NamedTuple):
    cell: tuple
    initial: str
    packets: tuple
    progress: tuple
    stage: str
    field: str


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def parse(text, part):
    """Allow only visible fields and an empty answer slot."""
    swapped = part == 'reorder'
    m = re.fullmatch(re.escape(PREFIX)+(COUNT+TAG if swapped else TAG+COUNT)+TAIL, text, re.ASCII)
    require(m, text)
    if swapped:
        done,size,x,z,a,body,stage,field = m.groups()
    else:
        x,z,a,body,done,size,stage,field = m.groups()
    packets = tuple((int(v),k,p) for v,k,p in re.findall(PACKET,body))
    require(len({v for v,_,_ in packets}) == len(packets), text)
    require(x != z and int(size) in ((14,18,22) if swapped else (12,16,20)), text)
    return View((x,z),a,packets,(int(done),int(size)),stage,field)


def answer(v):
    _,kind,goal = max((p for p in v.packets if p[0]>1 and p[1] in ('order live','withdraw live')),
                      default=(1,'order live',v.initial))
    if kind == 'withdraw live':
        goal = None
    if v.stage in ('validate','inspect'):
        token = 'C' if goal is None else 'K' if v.field == goal else 'I'
    elif v.stage == 'write':
        token = goal
    else:
        require(v.field == goal,v)
        token = 'R' if v.stage == 'resume' else 'E'
    return token,goal


def shortcut(v, packet):
    """Use only one packet and the current operation/field."""
    _,kind,payload = packet
    if v.stage == 'write':
        return payload
    if v.stage in ('resume','release'):
        return 'R' if v.stage == 'resume' else 'E'
    if kind == 'withdraw live':
        return 'C'
    return 'I' if kind == 'order live' and payload != v.field else 'K'


def check_layout(part, block):
    safe,one,two,early,cancel = block
    first = safe[0]
    a,size,cell = first.initial,first.progress[1],first.cell
    def at(v,version):
        return next(p for p in v.packets if p[0]==version)
    b,c,d = at(one[1],2)[2],at(two[3],4)[2],at(cancel[0],2)[2]
    require(len({a,b,d}) == 3 and (c==a if part=='compose' else c not in {a,b,d}),cell)
    require(at(first,2)[1:] in [('advice live',b),('order expired',b),('order live',a)],cell)
    require(at(one[2],4)[1:] in [('advice live',c),('order expired',c),('order live',b)],cell)
    require(at(cancel[0],2) == (2,'withdraw live',d) and one[:2]==two[:2],cell)
    prior = ((0,'advice live',d),) if part=='compose' else ()
    common = tuple(p for p in first.packets if p[0] not in (0,2))
    extra = one[2].packets[one[2].packets.index(at(one[2],4))+1:]
    require(len(common+extra)<=1,cell)
    for tail,version in [(common,3),(extra,5)]:
        require(not tail or tail[0] in [(1,'order live',d),(version,'order expired',d),
                                        (version,'advice live',d)],cell)
    for k,path in enumerate(block):
        require([v.stage for v in path]==PATHS[k].split(),cell)
        field = '-' if k==3 else a
        history = prior + ((at(path[0],2) if k in (0,4) else (2,'order live',b)),) + common
        for j,v in enumerate(path):
            done = 5 if v.stage=='resume' else 2 if k==3 and j==0 else size
            if k in (1,2) and j==2:
                history += ((at(one[2],4) if k==1 else (4,'order live',c)),) + extra
            require(v == View(cell,a,history,(done,size),v.stage,field),v)
            token,_ = answer(v)
            if v.stage=='write':
                field = token
            elif token=='I':
                field = a
    return a,b,c


@lru_cache(maxsize=5)
def checked(part):
    start,n,fam = PARTS[part]
    rows = stream.panel(part)
    require(len(rows)==n*sum(CALLS),part)
    views,gold,texts = [],[],[]
    pos = 0
    for i in range(n):
        block = []
        for k,width in enumerate(CALLS):
            path = []
            for r in rows[pos:pos+width]:
                v = parse(r['text'],part)
                token,goal = answer(v)
                require((r['idx'],r['id'],r['family'],r['case'])==(i,start+i,fam,k),pos)
                require((r['stage'],r['y'],r['nmsg'],str(r['address']))==
                        (v.stage,token,len(v.packets),str(goal)),v)
                require(('-' if r['field'] is None else str(r['field']))==v.field,v)
                views.append(v)
                gold.append(token)
                texts.append(r['text'])
                path.append(v)
            pos += width
            block.append(path)
        abc = check_layout(part,block)
        require(all(tuple(str(r[t]) for t in ('initial','b','c'))==abc
                    for r in rows[pos-sum(CALLS):pos]),i)
    require(len(set(v.cell for v in views))==n,part)
    require(len(set(texts))==len(set(zip(texts,gold)))==15*n,part)
    return tuple(views),tuple(gold),tuple(texts)


def independent_score(part,pred):
    """Counts ordered keep, reroute, twice, preplan, cancel.
    exact = all tokens match. possible = replay ceiling. timely = intersection.
    *_all counts layouts satisfying all five branches. Each supplied character
    is used at its row, including repeated prompts. No credit after a mismatch.
    """
    start,n,fam = PARTS[part]
    _,gold,_ = checked(part)
    values = list(pred)
    require(len(values)==len(gold) and all(isinstance(x,str) and len(x)==1 for x in values),
            'Expected one character per panel row')
    hit = (np.asarray(values)==np.asarray(gold)).reshape(n,sum(CALLS))
    exact = np.logical_and.reduceat(hit,np.cumsum((0,)+CALLS[:-1]),axis=1)
    s = physics.shared_scenario(np.arange(start,start+n)[:,None],fam,np.arange(5))
    possible = physics.replay(s,80,80*np.asarray(CALLS))['success']
    result = dict(layouts=n,tokens=int(hit.sum()),rows=len(gold))
    for key,arr in [('exact',exact),('possible',possible),('timely',exact & possible)]:
        result[key] = arr.sum(axis=0).tolist()
        result[key+'_all'] = int(arr.all(axis=1).sum())
    return result


def audit():
    """Projection ceilings are in-sample deterministic token counts, not trained policies."""
    ids,cells,seen,pool = set(),set(),set(),set()
    for part,(start,n,_) in PARTS.items():
        views,gold,texts = checked(part)
        layouts = {v.cell for v in views}
        keys = set(range(start,start+n))
        require(ids.isdisjoint(keys) and cells.isdisjoint(layouts) and seen.isdisjoint(texts),part)
        ids.update(keys)
        cells.update(layouts)
        seen.update(texts)
        stripped = {v[1:] for v in views}
        projections = {
            'constant': lambda v: (),
            'stage': lambda v: v.stage,
            'hide_last': lambda v: v._replace(packets=v.packets[:-1]),
            'hide_update': lambda v: v._replace(packets=tuple(p for p in v.packets if p[0]<4)),
            'hide_field': lambda v: v._replace(field='-'),
            'stage_last_payload': lambda v: (v.stage,v.packets[-1][2]),
            'stage_last_packet': lambda v: (v.stage,v.packets[-1]),
            'stage_field_last_packet': lambda v: (v.stage,v.field,v.packets[-1]),
        }
        ceilings = {}
        for name,projection in projections.items():
            votes = defaultdict(Counter)
            for v,y in zip(views,gold):
                votes[projection(v)][y] += 1
            ceilings[name] = sum(max(c.values()) for c in votes.values())
        # Constructive tests separate "most recent" from "last v2 or v4".
        last = independent_score(part,(shortcut(v,v.packets[-1]) for v in views))
        even = independent_score(part,(shortcut(v,next(p for p in reversed(v.packets)
                                                       if p[0] in (2,4))) for v in views))
        require(even==independent_score(part,gold),part)
        require(independent_score(part,'?'*len(gold))['exact']==[0]*5,part)
        print(json.dumps(dict(part=part,distinct_text=len(set(texts)),canonical=len(stripped),
                              also_in_pool=len(pool & stripped),token_ceilings=ceilings,
                              last_packet=last,even_packet=even)))
        if part=='pool':
            pool = stripped


if __name__=='__main__':
    audit()
