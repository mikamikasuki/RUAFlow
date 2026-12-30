"""Prospective external producer. The latest cached proposal is read at review.
Four-clock experiment: two state Poisson switches at 0.15/s (B -> C) and 0.35/s (C -> B).
Periodic caches, uniform read phase. Primary 1 s refresh. Separately 0.1 and 5 s.
Fresh layouts, frozen 7 cycle and 7 repeat policies, independent equipment and update paths.
Predict the peak and expected mass before sampling the source or fitting/scoring the response.
"""
from history import *
import held
from physics import shared_scenario,replay
PERIODS=[.1,1.,5.]
PART='producer'
def init():
    setup()
    if PART not in st.SPLITS:
        available=set(itertools.permutations(range(10,99),2))-set(st.CELLS)
        st.CELLS.extend(random.Random('async-writer-3701').sample(sorted(available),COUNT))
        st.SPLITS[PART]=vs.PARTS[PART]=(3650000,COUNT,1)
    vs.checked(PART)
    assert len(set(st.CELLS))==len(st.CELLS)
    return st.panel(PART)
def forecast():
    data=list(csv.DictReader((OLD/'endpoint_curve.csv').open()))
    saved=[]
    for f in (0,1):
        s,l=np.array([[int(d['short']),int(d['long'])] for d in data if int(d['family'])==f]).T/131072.
        for T in PERIODS:
            z=.21*(1+np.expm1(-.5*T)/(.5*T))
            price=np.minimum((.3-z)*(s-l),z*l)
            t=int(price.argmax())
            saved.append(dict(profile=f,T=T,mismatch=2*z,time=t,gap_pp=100*price[t]))
    return saved
def gpu():
    from square_study import Engine,post,PeftModel
    from decoder import make
    import torch,gc
    init()
    held.setup=init;held.TAG=PART
    texts=held.prompts()
    engine=Engine(st.getpaths())
    out=[]
    with torch.no_grad():
        wd=post.head(engine)
        for width in (80,88,96):
            tt=engine.tok(texts,add_special_tokens=False,padding='max_length',max_length=width,return_tensors='pt')
            assert tt.input_ids.shape[1]==width and engine.tok.padding_side=='right'
            inp=tt.input_ids.cuda()
            h=torch.empty(len(texts),width,engine.lm.config.hidden_size,device='cuda',dtype=torch.bfloat16)
            for i in range(0,len(texts),32):
                h[i:i+32]=make(engine,inp[i:i+32],0,post.CUT)
            data=dict(h=h,lens=tt.attention_mask.sum(1).cuda(),ix=torch.arange(len(h),device='cuda'))
            for arm in ('square','triplet'):
                for seed in SEEDS:
                    p=dirname(arm,seed)
                    model=PeftModel.from_pretrained(engine.lm,p,is_trainable=False,local_files_only=True)
                    model.eval()
                    z=post.evaluate(engine,data,wd)
                    ref=engine.lm.model(input_ids=inp[:32],use_cache=False).last_hidden_state
                    assert torch.isfinite(z).all() and torch.equal(z[:32].argmax(1),(ref[torch.arange(32),data['lens'][:32]-1]@wd.T).argmax(1))
                    pred=''.join(st.SYMBOLS[j] for j in z.argmax(1).cpu().tolist())
                    out.append(dict(arm=arm,seed=seed,width=width,pred=pred))
                    csvout(HERE/'producer_predictions.csv',out)
                    engine.lm=model.unload()
                    print(width,arm,seed,flush=True)
            del data,h
            gc.collect();torch.cuda.empty_cache()
    engine.close()
if __name__=='__main__':
    path=HERE/'cache_forecast.csv'
    est=forecast()
    if 'predict' in sys.argv:
        print(est)
        csvout(path,est)
        init()
    if 'gpu' in sys.argv:
        assert [list(map(str,d.values())) for d in est]==list(csv.reader(path.open()))[1:]
        gpu()
