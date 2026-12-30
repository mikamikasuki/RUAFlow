"""Control and language-token training with an exactly cached frozen prefix."""
from decoder import *
from train import score,write
from engine import Engine
from peft import LoraConfig,get_peft_model
import argparse

CUT=22
def new(eng,seed,rank,targets):
    torch.manual_seed(seed)
    cfg=LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=0.,target_modules=targets.split(','),
        layers_to_transform=list(range(CUT,len(eng.lm.model.layers))),layers_pattern='layers',bias='none',task_type='CAUSAL_LM')
    adapter=get_peft_model(eng.lm,cfg)
    assert all(not p.requires_grad for z in eng.lm.model.layers[:CUT] for p in z.parameters())
    return adapter
def head(eng):
    ids=[eng.tok.encode(k,add_special_tokens=False) for k in SYMBOLS]
    assert all(len(z)==1 for z in ids)
    return eng.lm.lm_head.weight[[z[0] for z in ids]].detach()
def batch_logits(eng,d,idx,wd):
    ix=d['ix'][idx]
    return logits(eng,d['h'][ix],d['lens'][ix],CUT,wd)
@torch.no_grad()
def evaluate(eng,d,wd,bs=32):
    eng.lm.eval()
    return torch.cat([logits(eng,d['h'][i:i+bs],d['lens'][i:i+bs],CUT,wd) for i in range(0,len(d['h']),bs)])[d['ix']]
# Each block: plan validation, checking a new proposal, changing a proposal
# with fixed history, editing the target, and ordinary continuation steps.
PAIRS=np.array([[0,1],[3,8],[8,10],[2,9],[13,16],[4,5],[11,12],[14,15]])
def design(pool,method,count,seed):
    n=len(pool['rr'])
    gen=np.random.default_rng(seed+100)
    labels=np.array([r['y'] for r in pool['rr']])
    stages=np.array([r['stage'] for r in pool['rr']])
    if method in ['class','stage','original','uniform','ordinary']:
        ids=labels if method=='class' else stages if method=='stage' else np.char.add(stages,labels) if method=='original' else np.zeros(n)
        inv,freq=np.unique(ids,return_inverse=True,return_counts=True)[1:]
        p=1/freq[inv]
        if method=='ordinary':p*=np.isin(stages,['write','resume','release'])
        return gen.choice(n,count,p=p/p.sum()),np.zeros(count//2,dtype=bool)
    w=pool['weight'].cpu().numpy().astype(bool)
    if method in ('edges','shuffle','untimed','flat','relocate'):
        # Keep fixed-budget examples at the frontier. Cross changes to
        # the packet, proposal and binding payload, and include anchors.
        rr=pool['rr'][::17]
        role=np.array([[q['quota'],q['recent']] for q in rr])
        # Three cross-history contrasts, two other challenges, three anchors.
        edges=np.array([[0,1],[3,8],[8,10],[2,9],[13,16],[4,5],[11,12],[14,15]])
        block=np.array([0,1,2,3,4,5,0,1,2,3,4,6,0,1,3,7])
        if method=='flat':block=np.array([0,1,2,3,4,5,6,7]*2)
        a=[]
        for k,needed in enumerate(([0,1],[1,2],[2],[1,2],[3,4],[1],[2],[3])):
            good=w[:,needed].all(1)
            weight=good.astype(float)
            if method=='untimed':weight[:]=1.
            a.append(gen.choice(len(rr),count//2,p=weight/weight.sum()))
        b=np.tile(block,count//32)
        choices=17*np.array(a)[b,np.arange(len(b)),None]+edges[b]
        assert np.all(labels[choices[:,0]]!=labels[choices[:,1]])
        if method=='shuffle':
            # Same multiset at every reported checkpoint. Destroy within-step pairing.
            for piece in choices.reshape(-1,1024):gen.shuffle(piece)
        if method=='relocate':
            # Move rejection labels to an earlier interrupt in the same layout.
            prev=choices.copy()
            choices[choices%17==8]-=7
            assert np.array_equal(labels[choices],labels[prev])
        return choices.ravel(),b<4
    raise ValueError(method)
def train_run(eng,pool,dev,method,seed,steps,lr,bs,rank,targets,beta,save=None):
    wd=head(eng)
    adapter=new(eng,seed,rank,targets)
    params=[p for p in adapter.parameters() if p.requires_grad]
    print('trainable',sum(t.numel() for t in params),flush=True)
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    assert beta==0
    ind,act=design(pool,method,max(steps)*bs,seed)
    ix=torch.as_tensor(ind.reshape(-1,bs),device='cuda')
    act=torch.as_tensor(act.reshape(-1,bs//2),device='cuda')
    times=time.perf_counter();losses=[];out=[];preds=[]
    norm=0
    for k in range(len(ix)):
        index=ix[k]
        eng.lm.train()
        z=batch_logits(eng,pool,index,wd)
        y=pool['y'][index]
        loss=F.cross_entropy(z,y)
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=nn.utils.clip_grad_norm_(params,1.)
        opt.step();losses.append(loss.detach())
        if (k+1)%32==0:print('step',k+1,round(torch.stack(losses[-32:]).mean().item(),4),round(time.perf_counter()-times,1),flush=True)
        if k+1 in steps:
            assert torch.isfinite(norm).item()
            z=evaluate(eng,dev,wd)
            pred=z.argmax(1)
            r=dict(name=method,seed=seed,step=k+1,lr=lr,beta=beta,bs=bs,rank=rank,tokens=int(pool['lens'][pool['ix'][ix[:k+1].ravel()]].sum()),**score(dev,pred))
            print('development',method,k+1,r['joint'],r['both'],r['review'],r['pair'],[r['c'+str(j)] for j in range(5)],flush=True)
            out.append(r);preds.append(pred.cpu().numpy().astype(np.uint8))
            if save:
                path=HERE/save/f'{method}_{seed}_{k+1}'
                adapter.save_pretrained(path,safe_serialization=True,save_embedding_layers=False)
                np.save(path/'examples.npy',ix[:k+1].cpu().numpy().astype(np.int16))
                (path/'README.md').unlink(missing_ok=True)
    print('elapsed',round(time.perf_counter()-times,1),'MB',torch.cuda.max_memory_allocated()>>20)
    eng.lm=adapter.unload()
    assert not any(p.requires_grad for p in eng.lm.parameters())
    return out,preds
