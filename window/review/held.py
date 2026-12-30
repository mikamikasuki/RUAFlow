"""Blind evaluation on new cells. Predict all necessary prefixes and check strict, timely completion."""
from history import *
from physics import shared_scenario,replay
def prompts():
    rows=setup()
    texts=[]
    for j in range(COUNT):
        block=rows[j*17:(j+1)*17]
        for k in [3,10]:
            b=block[k]
            goal=str(b['address'])
            for a in range(4):
                u=corners.revise(b,a,TAG)
                assert u['y']==('K' if str(a)==goal else 'I')
                texts.append(u['text'])
            write=b['text'].replace(f"inspect {goal}.",f"write {b['initial']}.")
            assert vs.answer(vs.parse(write,TAG))[0]==goal
            texts.extend([write,block[k+1]['text'],block[k+2]['text']])
    assert len(set(texts))==len(texts)==14*COUNT
    return texts
def predict():
    from square_study import Engine,post,PeftModel
    from decoder import make
    import torch,gc
    eng=Engine(st.getpaths())
    texts=prompts()
    with torch.no_grad():
        wd=post.head(eng)
        for width in (80,88,96):
            table=HERE/f'pred{width}.csv'
            if table.exists() and len(list(csv.DictReader(table.open())))==28:continue
            tt=eng.tok(texts,add_special_tokens=False,padding='max_length',max_length=width,return_tensors='pt')
            assert tt.input_ids.shape[1]==width and eng.tok.padding_side=='right'
            inp=tt.input_ids.cuda()
            h=torch.empty(len(texts),width,eng.lm.config.hidden_size,device='cuda',dtype=torch.bfloat16)
            for i in range(0,len(texts),32):
                h[i:i+32]=make(eng,inp[i:i+32],0,post.CUT)
            data=dict(h=h,lens=tt.attention_mask.sum(1).cuda(),ix=torch.arange(len(h),device='cuda'))
            records=[]
            for arm in ARMS:
                for seed in SEEDS:
                    p=dirname(arm,seed)
                    model=PeftModel.from_pretrained(eng.lm,p,is_trainable=False,local_files_only=True)
                    model.eval()
                    z=post.evaluate(eng,data,wd)
                    assert torch.isfinite(z).all()
                    ref=eng.lm.model(input_ids=inp[:32],use_cache=False).last_hidden_state
                    assert torch.equal(z[:32].argmax(1),(ref[torch.arange(32),data['lens'][:32]-1]@wd.T).argmax(1))
                    pred=''.join(st.SYMBOLS[j] for j in z.argmax(1).cpu().tolist())
                    records.append(dict(arm=arm,seed=seed,width=width,model_sha256=hashlib.sha256((p/'adapter_model.safetensors').read_bytes()).hexdigest(),pred=pred))
                    csvout(table,records)
                    eng.lm=model.unload()
                    print(width,arm,seed,flush=True)
            del data,h
            gc.collect();torch.cuda.empty_cache()
    eng.close()
def score():
    texts=prompts()
    gold=np.array([vs.answer(vs.parse(s,TAG))[0] for s in texts]).reshape(COUNT,2,7)
    valid=gold[:,:,:4]=='K'
    assert np.all(valid.sum(2)==1)
    sec=st.mechanical(TAG,80)
    timing=np.where(valid,sec[:,1,None,None],sec[:,2,None,None])
    assert np.all(timing.all((1,2))==sec[:,2])
    rows=[]
    for width in (80,88,96):
        for q in csv.DictReader((HERE/f'pred{width}.csv').open()):
            seq=np.array(list(q['pred'])).reshape(COUNT,2,7)
            right=seq==gold
            ok=right[:,:,:4] & right[:,:,5:].all(2)[:,:,None]
            complete=ok & (valid|(right[:,:,4,None] & (valid & right[:,:,:4]).any(2)[:,:,None]))
            final=complete&timing
            # Second implementation. Run each installed field up to the first wrong symbol.
            for i in range(COUNT):
                for j in range(2):
                    goal=int(gold[i,j,4])
                    t=seq[i,j]
                    for a in range(4):
                        z=(''.join(t[[a,5,6]])=='KRE' and sec[i,1]) if goal==a else (''.join(t[[a,4,goal,5,6]])=='I'+str(goal)+'KRE' and sec[i,2])
                        assert z==final[i,j,a]
            all8=final.all((1,2))
            rows.append(dict(arm=q['arm'],seed=q['seed'],width=width,review8=right[:,:,:4].all((1,2)).sum(),keep=right[:,:,:4][valid].sum(),reject0=(right[:,0,:4]&~valid[:,0]).sum(),reject1=(right[:,1,:4]&~valid[:,1]).sum(),written0=right[:,0,4].sum(),written1=right[:,1,4].sum(),delivered=final.sum(),all8=all8.sum(),opportunities=timing.sum(),possible=sec[:,2].sum()))
    csvout(HERE/'metrics.csv',rows)
    vals={}
    for m in ARMS:
        z=np.array([[i['keep'],i['reject0'],i['reject1'],i['written0'],i['written1'],i['review8'],i['delivered'],i['all8']] for i in rows if i['arm']==m]).reshape(3,7,-1)
        print(m,z.sum(1),z[0,:,-1],np.max(abs(z-z[0]),axis=(0,1)))
        vals[m]=z[0,:,-1]
    print('possible',sec[:,2].sum(),timing.sum())
    for k,l in [('foil','change'),('change','triplet'),('square','foil')]:
        x=(vals[k]-vals[l])/3.84
        u=np.random.default_rng(10345).integers(0,7,(100000,7))
        print(k,l,x.mean(),np.percentile(x[u].mean(1),[2.5,97.5]),(x>0).sum())
if __name__=='__main__':
    if 'predict' in sys.argv:predict()
    if 'score' in sys.argv:score()
    if 'test' in sys.argv:print(len(prompts()))

