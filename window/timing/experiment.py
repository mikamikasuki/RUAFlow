"""History-only timing experiment. 16 sampled prior durations, no probability, mean or support fields.
Train 320x32 without replacement, three seeds. Hold out both durations and masses.
Three independent evaluation histories per law, one shared across the 80 ready states per law.
Primary width 80, first replication also at 88 and 96. Same (a,k) reassignment is exact over x.
The DP accounts for latent input collisions by averaging counterfactual wait advantages
over the training laws compatible with the visible sequence. Test uses the actual physical law.
"""
from pathlib import Path
import os,sys,time,hashlib
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'sorter'))
sys.path.insert(0,str(root.parent/'review'))
os.environ.update(HF_HUB_OFFLINE='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1')
import waittest as w, stream
from engine import Engine
from decoder import make
from peft import PeftModel
import post,torch,numpy as np
t0=time.monotonic()
def log(*v):print(round(time.monotonic()-t0,1),*v,flush=True)
seeds=[1951,2423,3613]
def rows(train,rep):
    rng=np.random.default_rng(503671+rep+100*int(train))
    laws=list(w.population(train))
    adv=np.array([hold-p[1:] for k,a,x,f,U,R,p,hold in laws])
    keys=[];indices=[];labeled={}
    for i,(k,a,x,f,U,R,p,hold) in enumerate(laws):
        groups=80 if train else 1
        samples=rng.choice(np.arange(1,81),p=f,size=(groups,16)).tolist()
        for j in range(80):
            key=(a,tuple(samples[j if train else 0]),j)
            keys.append(key);indices.append(i)
    for key,i in zip(keys,indices):
        a,seq,j=key
        if train:
            if key not in labeled:
                prob=np.array([np.prod(f[np.array(seq)-1]) if rate==a else 0. for _,rate,_,f,*_ in laws])
                assert prob.sum()>0
                labeled[key]=int(prob@adv[:,j]>0.)
            target=labeled[key]
        else:target=int(adv[i,j]>0.)
        txt=f"Four targets. Jump per mille {a}. Last calls: "+' '.join(f'{v:02d}' for v in seq)+f". Travel 7. Slack {j+1:02d}. W wait C commit. Answer:"
        yield txt,target
def pack(train,width,rep):
    texts,y=zip(*rows(train,rep));n=len(y)
    tok=eng.tok(list(texts),add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=width)
    inp=tok.input_ids.cuda();lens=tok.attention_mask.sum(1).cuda()
    assert inp.shape[1]==width and eng.tok.padding_side=='right'
    log('pack',train,rep,n,len(set(texts)),int(lens.min()),int(lens.max()),width)
    h=torch.empty(n,width,eng.lm.config.hidden_size,dtype=torch.bfloat16,device='cuda')
    with torch.no_grad():
        for i in range(0,n,32):h[i:i+32]=make(eng,inp[i:i+32],0,post.CUT)
    return dict(h=h,ix=torch.arange(n,device='cuda'),lens=lens,y=torch.tensor(y,device='cuda'),inputs=inp)
def fit(d,seed):
    adapter=post.new(eng,seed,16,'q_proj,v_proj')
    params=[p for p in adapter.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0008,weight_decay=0.)
    ind=np.random.default_rng(seed).choice(len(d['y']),size=(320,32),replace=False)
    for j,ix in enumerate(torch.as_tensor(ind,device='cuda')):
        eng.lm.train()
        z=post.batch_logits(eng,d,ix,wd)
        loss=torch.nn.functional.cross_entropy(z,d['y'][ix])
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if (j+1)%80==0 or j==0:log('fit',seed,j+1,float(loss.detach()),round(torch.cuda.max_memory_allocated()/1e9,2))
    adapter.save_pretrained(root/str(seed),safe_serialization=True,save_embedding_layers=False)
    eng.lm=adapter.unload()
def run():
    global eng,wd
    log('load',torch.cuda.mem_get_info())
    eng=Engine(stream.getpaths());ids=[eng.tok.encode(ch,add_special_tokens=False) for ch in 'CW']
    assert all(len(x)==1 for x in ids)
    wd=eng.lm.lm_head.weight[[x[0] for x in ids]].detach()
    need=[seed for seed in seeds if not (root/str(seed)/'adapter_model.safetensors').exists()]
    if need:
        d=pack(True,80,0)
        for seed in need:fit(d,seed)
        del d;torch.cuda.empty_cache()
    with torch.no_grad():
        for rep,width in [(0,80),(1,80),(2,80),(0,88),(0,96)]:
            fn=root/f'pred_{rep}_{width}.npz'
            if fn.exists():continue
            d=pack(False,width,rep);out={}
            for seed in [0]+seeds:
                if seed:adapter=PeftModel.from_pretrained(eng.lm,root/str(seed),is_trainable=False,local_files_only=True)
                z=post.evaluate(eng,d,wd);assert torch.isfinite(z).all()
                ref=eng.lm.model(input_ids=d['inputs'][:32],use_cache=False).last_hidden_state
                assert torch.equal(z[:32].argmax(1),(ref[torch.arange(32),d['lens'][:32]-1]@wd.T).argmax(1))
                pred=z.argmax(1)
                out[str(seed)]=pred.cpu().numpy().astype(bool)
                log('eval',rep,width,seed,int((d['y']==pred).sum()))
                if seed:eng.lm=adapter.unload()
            np.savez_compressed(fn,**out)
            del d;torch.cuda.empty_cache()
    eng.close();log('done')
if __name__=='__main__':run()
