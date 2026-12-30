from stream import *
from verify_stream import PARTS,checked,independent_score
from study import key
import factor,corners,csv,sys
ARMS=['triplet','square','foil']
SEEDS=list(range(42001,42008))
STEPS=[384]
FOLDER='replicate_adapters'
N=384
PART='replication'
def split():
    factor.fresh()
    if PART not in SPLITS:
        cells=set(itertools.permutations(range(10,99),2))-set(CELLS)
        CELLS.extend(random.Random('cycle-replication-2026-v2').sample(sorted(cells),N))
        SPLITS[PART]=PARTS[PART]=(910000,N,1)
    assert len(set(CELLS))==len(CELLS)
    views,_,_=checked(PART)
    assert len(set(v.cell for v in views)&set(CELLS[:-N]))==0
    return mechanical(PART)
def fit(arms=ARMS,devfile='replicate_dev.csv'):
    from square_study import Engine,packed,CUT,extra_keys,post,write
    import torch,gc
    eng=Engine(getpaths())
    pool=packed(eng,'pool',80)
    rows=corners.extra('pool')
    h,lens=extra_keys(eng,rows)
    assert torch.equal(lens[::2],lens[1::2])
    n=len(pool['h'])
    pool['h']=torch.cat([pool['h'],h])
    pool['lens']=torch.cat([pool['lens'],lens])
    pool['ix']=torch.cat([pool['ix'],n+torch.arange(len(h),device='cuda')])
    pool['rr'].extend(rows)
    pool['y']=torch.as_tensor([SYMBOLS.index(r['y']) for r in pool['rr']],device='cuda')
    del h;torch.cuda.empty_cache()
    dev=packed(eng,'dev',80)
    post.design=corners.design
    path=HERE/devfile
    report=list(csv.DictReader(open(path))) if path.exists() else []
    for seed in SEEDS:
        for m in arms:
            if all((HERE/FOLDER/key(m,seed,k)/'adapter_model.safetensors').exists() for k in STEPS) and sum(1 for r in report if r['name']==m and int(r['seed'])==seed)==len(STEPS):continue
            rr,_=post.train_run(eng,pool,dev,m,seed,STEPS,.0008,32,16,'q_proj,v_proj',0.,FOLDER)
            report+=rr
            write(path,report)
            gc.collect();torch.cuda.empty_cache()
    eng.close()

if __name__=='__main__':
    if sys.argv[1:]==['warm']:
        SEEDS=[1951,2423,3613]
        FOLDER='cross'
        fit(['square'],'warm_dev.csv')
    else:
        assert not sys.argv[1:]
        fit()
