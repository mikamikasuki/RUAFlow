"""Fixed policy-learning test of the stochastic completion recursion.
Local Qwen3-1.7B, three fresh LoRA fits, 320 updates x 32 examples, no checkpoint selection.
Compare to frozen decisions, immediate release, best common threshold supplied k and a but
blind to masses, and DP. Compare predictions in pairs where only the masses change.
Train/test values of k and x are disjoint. No calls consume simulation ticks in this policy test.
"""
from history import *
from release import discrete_values
import gc
RUNS=[1951,2423,3613]
def population(train):
    for k in range(10 if train else 12,31,4):
        for a in [15,35]:
            for x in range(4 if train else 2,49,4):
                f=np.zeros(80); f[[k-1,39,79-k]]=np.array([x,100-2*x,x])*.01
                assert abs(f@np.arange(1,81)-40)<1.e-10
                U,R,p=discrete_values(4,a*.001,f)
                hold=(1-a*.001)*R[:-1,-1]+a*.001*U[:-1,-1]
                yield k,a,x,f,U,R,p,hold
def items(train):
    for k,a,x,f,U,R,p,hold in population(train):
        for h in range(1,81):
            text=f'Ready. Four targets. Jump per mille {a}. Service ticks {k}/40/{80-k}. Percent {x:02d}/{100-2*x:02d}/{x:02d}. Mean 40. Travel 7. Slack {h:02d}. W wait C commit. Answer:'
            yield text, int(hold[h-1]>p[h])
def gpu():
    from square_study import Engine,post,PeftModel
    from decoder import make
    import torch
    eng=Engine(st.getpaths())
    ids=[eng.tok.encode(ch,add_special_tokens=False) for ch in 'CW']
    assert all(len(x)==1 for x in ids)
    wd=eng.lm.lm_head.weight[[x[0] for x in ids]].detach()
    @torch.no_grad()
    def pack(train,width):
        text,y=zip(*items(train)); n=len(y)
        assert n==len(set(text)) and eng.tok.padding_side=='right'
        tt=eng.tok(list(text),add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=width)
        assert tt.input_ids.shape[1]==width
        inp=tt.input_ids.cuda();lens=tt.attention_mask.sum(1).cuda()
        print('pack',train,n,int(lens.min()),int(lens.max()),width,flush=True)
        h=torch.empty(n,width,eng.lm.config.hidden_size,dtype=torch.bfloat16,device='cuda')
        for i in range(0,n,32):
            h[i:i+32]=make(eng,inp[i:i+32],0,post.CUT)
        return dict(h=h,ix=torch.arange(n,device='cuda'),lens=lens,y=torch.tensor(y,device='cuda'),inputs=inp)
    root=HERE/'timefits'
    def fit(data,seed):
        adapter=post.new(eng,seed,16,'q_proj,v_proj')
        params=[p for p in adapter.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=.0008,weight_decay=0.)
        ind=np.random.default_rng(seed).choice(len(data['y']),size=(320,32),replace=False)
        for j,ix in enumerate(torch.as_tensor(ind,device='cuda')):
            eng.lm.train()
            z=post.batch_logits(eng,data,ix,wd)
            loss=torch.nn.functional.cross_entropy(z,data['y'][ix])
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
            if (j+1)%80==0: print(seed,j+1,float(loss.detach()),flush=True)
        adapter.save_pretrained(root/str(seed),safe_serialization=True,save_embedding_layers=False)
        eng.lm=adapter.unload()
    d=pack(True,80)
    for seed in RUNS:
        if not (root/str(seed)/'adapter_model.safetensors').exists():fit(d,seed)
    del d
    gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():
        out=[]
        for width in [80,88,96]:
            d=pack(False,width)
            for seed in [0]+RUNS:
                if seed:adapter=PeftModel.from_pretrained(eng.lm,root/str(seed),is_trainable=False,local_files_only=True)
                z=post.evaluate(eng,d,wd);assert torch.isfinite(z).all()
                ref=eng.lm.model(input_ids=d['inputs'][:32],use_cache=False).last_hidden_state
                assert torch.equal(z[:32].argmax(1),(ref[torch.arange(32),d['lens'][:32]-1]@wd.T).argmax(1))
                pred=''.join('CW'[i] for i in z.argmax(1).cpu().tolist())
                out.append(dict(seed=seed,width=width,pred=pred))
                csvout(HERE/'timepred.csv',out)
                print(width,seed,int((d['y']==z.argmax(1)).sum()),flush=True)
                if seed:eng.lm=adapter.unload()
            del d
            gc.collect();torch.cuda.empty_cache()
    print('peak memory',torch.cuda.max_memory_allocated()/1e9)
    eng.close()
def runpolicy(a,f,p,pred):
    # Forward propagation after a fresh start or a restart at each time, independent of backward values.
    a*=.001
    pending=np.zeros(81); pending[80]=1.
    ready=np.zeros(81); win=0.
    for h in range(80,0,-1):
        if pred[h-1]:
            ready[h-1]+=(1-a)*ready[h]
            pending[h-1]+=a*ready[h]
        else:win+=p[h]*ready[h]
        nojump=(1-a)**np.arange(h)
        pending[:h][::-1]+=pending[h]*a*nojump*(1-np.r_[0.,f[:h-1].cumsum()])
        ready[:h][::-1]+=pending[h]*(1-a)*nojump*f[:h]
    return win+p[0]*ready[0]
def score():
    cases=list(population(False));y=np.array([hold>p[1:] for _,_,_,_,_,_,p,hold in cases])
    for (k,a,x,f,U,R,p,hold),policy in zip(cases,y):
        assert abs(runpolicy(a,f,p,policy)-U[-1,-1])<1.e-10
    us=np.stack([z[4][-1] for z in cases]).reshape(10,12,82)
    print('Immediate, reserve40, k/a common gate, DP',100*np.array([us[:,:,80].mean(),us[:,:,40].mean(),us[:,:,:-1].mean(1).max(-1).mean(),us[:,:,-1].mean()]),flush=True)
    i,j=np.triu_indices(12,1)
    def pair(z):return z.reshape(10,12,80)[:,i]!=z.reshape(10,12,80)[:,j]
    flip=pair(y)
    print('changes',flip.sum(),'out of',flip.size,'wait count',y.sum(),flush=True)
    if not (HERE/'timepred.csv').exists():return
    rows=[]
    for q in csv.DictReader((HERE/'timepred.csv').open()):
        pred=(np.array(list(q['pred']))=='W').reshape(len(cases),80)
        valid=(pred==y).reshape(10,12,80)
        vals=[runpolicy(a,f,p,policy) for (k,a,x,f,U,R,p,hold),policy in zip(cases,pred)]
        rows.append(dict(seed=q['seed'],width=q['width'],correct=valid.sum(),paired=(flip & valid[:,i]&valid[:,j]).sum(),falseflip=(~flip&pair(pred)).sum(),success=np.mean(vals)))
        print(rows[-1],flush=True)
    csvout(HERE/'timemetrics.csv',rows)
if __name__=='__main__':
    if 'gpu' in sys.argv:gpu()
    score()
