"""Controlled teaching of two factors apart, followed by an unseen combination."""
from heldout import *
from square_study import extra_keys
import factor as fa
def features(eng,obs):
    index=list(dict.fromkeys(t for t,y in obs))
    pos={s:i for i,s in enumerate(index)}
    tt=eng.tok(index,add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=80)
    assert tt.input_ids.shape[1]==80
    with torch.no_grad():
        h=torch.empty((len(index),80,eng.lm.config.hidden_size),device='cuda',dtype=torch.bfloat16)
        for k,x in enumerate(tt.input_ids.split(32)):
            h[k*32:k*32+len(x)]=make(eng,x.cuda(),0,CUT)
    ix=torch.tensor([pos[t] for t,y in obs],device='cuda')
    y=torch.tensor([SYMBOLS.index(y) for t,y in obs],device='cuda')
    return dict(h=h,lens=tt.attention_mask.sum(1).cuda(),ix=ix,y=y)
def warm(seed):return HERE/'cross'/fa.key('square',seed,384)
def alt(seed,arm):return HERE/'factor_adapters'/fa.key(arm,seed,fa.STEPS)
def adapt(eng,seed,arm):
    obs,ids,block=fa.lessons(seed,arm)
    torch.manual_seed(seed)
    wd=head(eng)
    d=features(eng,obs)
    a=PeftModel.from_pretrained(eng.lm,warm(seed),is_trainable=True)
    params=[p for p in a.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==688128
    opt=torch.optim.AdamW(params,lr=fa.RATE,weight_decay=0.)
    a.train()
    for k in range(fa.STEPS):
        j=slice(32*k,32*(k+1))
        z=batch_logits(eng,d,j,wd)
        loss=F.cross_entropy(z,d['y'][j])
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        if (k+1)%64==0:
            print(arm,seed,k+1,float(loss.detach()),flush=True)
            assert torch.isfinite(norm)
    path=alt(seed,arm)
    a.save_pretrained(path,safe_serialization=True,save_embedding_layers=False)
    (path/'README.md').unlink(missing_ok=True)
    np.savez(path/'schedule.npz',indices=ids,layout_level=block,answer=d['y'].cpu().numpy(),tokens=d['lens'][d['ix']].cpu().numpy())
    eng.lm=a.unload()
def test_all(eng):
    d=features(eng,fa.fresh())
    wd=head(eng)
    out=[]
    for seed in fa.SEEDS:
        for arm in fa.ARMS:
            a=PeftModel.from_pretrained(eng.lm,warm(seed) if arm=='warm' else alt(seed,arm),is_trainable=False)
            a.eval()
            z=evaluate(eng,d,wd)
            assert torch.isfinite(z).all()
            seq=''.join(SYMBOLS[x] for x in z.argmax(1).tolist())
            out.append(dict(seed=seed,arm=arm,pred=seq))
            write(HERE/'factor_trials.csv',out)
            eng.lm=a.unload()
            print('test',seed,arm,flush=True)
    fa.count()
if __name__=='__main__':
    fa.audit()
    eng=Engine(getpaths())
    if 'fit' in sys.argv:
        for seed in fa.SEEDS:
            for arm in fa.ARMS[1:]:
                adapt(eng,seed,arm)
                torch.cuda.empty_cache()
    if 'test' in sys.argv:test_all(eng)
    eng.close()
