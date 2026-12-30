from pathlib import Path
import sys,os,random,itertools,csv,json,hashlib
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'sorter'
sys.path.insert(0,str(OLD))
os.environ.update(MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',HF_HUB_OFFLINE='1')
import numpy as np
import stream as st, corners, replicate, verify_stream as vs
SEEDS=list(range(42001,42008))
ARMS=['triplet','change','foil','square']
TAG='extension'
COUNT=384
def csvout(path,rs):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,rs[0].keys());w.writeheader();w.writerows(rs)
def dirname(m,s):
    base=HERE/'fits' if m=='change' else OLD/'replicate_adapters'
    return base/f'{m}_{s}_384'
def setup():
    replicate.split()
    if TAG not in st.SPLITS:
        available=set(itertools.permutations(range(10,99),2))-set(st.CELLS)
        st.CELLS.extend(random.Random('held-authorization-v3').sample(sorted(available),COUNT))
        st.SPLITS[TAG]=vs.PARTS[TAG]=(1620000,COUNT,1)
    assert len(set(st.CELLS))==len(st.CELLS)
    vs.checked(TAG)
    return st.panel(TAG)
def change_rows():
    return [corners.revise(r,6-r['initial']-r['b']-r['c'],'pool') for r in st.panel('pool')[8::17]]
def schedule(pool,method,count,seed):
    assert method=='change'
    rep,flags=corners.design(pool,'triplet',count,seed)
    rep=rep.reshape(-1,32).copy()
    j=[2,6,10]
    assert (rep[:,j]%17==8).all()
    rep[:,j]=len(pool['weight'])*17+rep[:,j]//17
    return rep.ravel(),flags
def audit():
    ref=st.panel('pool')
    changes=change_rows()
    new=ref+changes
    old=ref+corners.extra('pool')
    assert all(r['y']=='I' and r['stage']=='inspect' for r in changes)
    w=dict(weight=st.mechanical('pool'))
    for s in SEEDS:
        ids=schedule(w,'change',12288,s)[0]
        for m in ('triplet','foil','square'):
            chosen=corners.design(w,m,12288,s)[0]
            path=dirname(m,s)/'examples.npy'
            if path.exists():assert np.array_equal(np.load(path).ravel(),chosen)
            assert [new[j]['y'] for j in ids]==[old[j]['y'] for j in chosen]
            changes0=0
            for j,k in zip(ids,chosen):
                a,b=new[j],old[k]
                if a['text']!=b['text']:
                    assert a['idx']==b['idx'] and a['y']==b['y']=='I'
                    if m=='foil':assert a['field']==b['field'] and a['address']!=b['address']
                    if m=='triplet':assert a['text'][:-10]==b['text'][:-10] and a['address']==b['address']
                    changes0+=1
            assert changes0==1152
    print('matched labels, locations and schedules',SEEDS,flush=True)
def train():
    from square_study import Engine,packed,extra_keys,post
    import torch,gc
    engine=Engine(st.getpaths())
    pool=packed(engine,'pool',80)
    extra=change_rows()
    h,lens=extra_keys(engine,extra)
    base_n=len(pool['h'])
    pool['h']=torch.cat([pool['h'],h]);pool['lens']=torch.cat([pool['lens'],lens])
    pool['ix']=torch.cat([pool['ix'],base_n+torch.arange(len(h),device='cuda')])
    pool['rr'].extend(extra)
    pool['y']=torch.tensor([st.SYMBOLS.index(r['y']) for r in pool['rr']],device='cuda')
    del h
    torch.cuda.empty_cache()
    dev=packed(engine,'dev',80)
    post.design=schedule
    for seed in SEEDS:
        z=dirname('change',seed)
        if (z/'dev.csv').exists():continue
        rec,_=post.train_run(engine,pool,dev,'change',seed,[384],.0008,32,16,'q_proj,v_proj',0.,str(HERE/'fits'))
        assert np.array_equal(np.load(z/'examples.npy').ravel(),schedule(pool,'change',12288,seed)[0])
        csvout(z/'dev.csv',rec)
        gc.collect();torch.cuda.empty_cache()
    engine.close()
if __name__=='__main__':
    audit()
    setup()
    if 'train' in sys.argv:train()
