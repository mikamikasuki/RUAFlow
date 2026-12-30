"""Run after speed.py. Offline only. One adapter is live at a time."""
from speed import *
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
from engine import Engine
import torch, time, gc
from decoder import make, logits
from peft import LoraConfig,get_peft_model,PeftModel
import torch.nn.functional as F
CUT=22
runs=[(s,m) for s in SEEDS for m in ('h1','h0')]
def folder(s,m):return ROOT/'fits'/f'{s}_{m}'
@torch.no_grad()
def encode(rows,width):
    t=eng.tok([r[0] for r in rows],add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=width)
    assert eng.tok.padding_side=='right' and t.input_ids.shape[1]==width and (t.attention_mask.sum(1)<=width).all()
    x=t.input_ids.cuda();lens=t.attention_mask.sum(1).cuda()
    h=torch.empty(len(rows),width,eng.lm.config.hidden_size,dtype=torch.bfloat16,device='cuda')
    for i in range(0,len(rows),32):
        h[i:i+32]=make(eng,x[i:i+32],0,CUT)
        if i==0:
            ref=eng.lm.model(input_ids=x[:32],use_cache=False).last_hidden_state
            assert torch.equal(ref,eng.lm.model.norm(make(eng,h[:32],CUT,28)))
    print('encoded',len(h),width, int(lens.max()),round(torch.cuda.memory_allocated()/2**30,1),flush=True)
    return h,lens,x
def init_hash(ps):
    a=hashlib.sha256()
    for p in ps:a.update(p.detach().float().cpu().numpy().tobytes())
    return a.hexdigest()
def fit_one(s,m,h,lens,y):
    target=folder(s,m)
    if (target/'summary.json').is_file():
        ans=json.loads((target/'summary.json').read_text())
        assert ans['lock']==sha(ROOT/'lock.json') and ans['model']==sha(target/'adapter_model.safetensors')
        return ans
    ids=schedule(routes()[:768],s,m)
    t0=time.perf_counter()
    torch.manual_seed(s)
    cfg=LoraConfig(r=16,lora_alpha=32,lora_dropout=0.,target_modules=['q_proj','v_proj'],layers_to_transform=list(range(CUT,28)),layers_pattern='layers',bias='none',task_type='CAUSAL_LM')
    adapter=get_peft_model(eng.lm,cfg)
    assert not any(p.requires_grad for z in eng.lm.model.layers[:CUT] for p in z.parameters())
    ps=[p for p in adapter.parameters() if p.requires_grad]
    init=init_hash(ps)
    opt=torch.optim.AdamW(ps,lr=8e-4,weight_decay=0.)
    ix=torch.tensor(ids,device='cuda')
    print('start',s,m,init[:12],flush=True)
    losses=[]
    eng.lm.train()
    for step,b in enumerate(ix,1):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(logits(eng,h[b],lens[b],CUT,head),y[b])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.detach())
        if step%128==0:print('step',step,float(torch.stack(losses[-32:]).mean()),round(time.perf_counter()-t0,2),flush=True)
    assert torch.isfinite(torch.stack(losses)).all()
    adapter.save_pretrained(target,safe_serialization=True,save_embedding_layers=False)
    (target/'README.md').unlink(missing_ok=True)
    eng.lm=adapter.unload();eng.lm.eval()
    assert not any(p.requires_grad for p in eng.lm.parameters())
    ans=dict(lock=sha(ROOT/'lock.json'),model=sha(target/'adapter_model.safetensors'),seed=s,arm=m,init=init,updates=step,labels=ix.numel(),input_tokens=int(lens[ix].sum()),order=digest(ids.tolist()),answers=digest(y[ix].tolist()),loss32=float(torch.stack(losses[-32:]).mean()),peak_mib=torch.cuda.max_memory_allocated()>>20)
    (target/'summary.json').write_text(json.dumps(ans,indent=2))
    return ans
def fit():
    h,lens,x=encode(tr,80)
    assert torch.equal(lens[2::17],lens[3::17])
    y=torch.tensor([ALPH.index(p[1]) for p in tr],device='cuda')
    pairs={}
    for s,m in runs:
        a=fit_one(s,m,h,lens,y)
        for k in ['init','input_tokens','labels','answers']:assert pairs.setdefault((s,k),a[k])==a[k]
        gc.collect();torch.cuda.empty_cache()
@torch.no_grad()
def evaluate(width):
    h,lens,x=encode(te,width)
    records=[]
    for s,m in runs:
        p=folder(s,m)
        model=PeftModel.from_pretrained(eng.lm,p,is_trainable=False,local_files_only=True)
        model.eval()
        z=torch.cat([logits(eng,h[i:i+32],lens[i:i+32],CUT,head) for i in range(0,len(h),32)])
        assert torch.isfinite(z).all()
        ref=eng.lm.model(input_ids=x[:32],use_cache=False).last_hidden_state
        assert torch.equal(z[:32].argmax(1),F.linear(ref[torch.arange(32,device='cuda'),lens[:32]-1],head).argmax(1))
        pred=''.join(ALPH[j] for j in z.argmax(1).cpu().tolist())
        records.append(dict(seed=s,arm=m,width=width,pred=pred,model=sha(p/'adapter_model.safetensors')))
        eng.lm=model.unload();del model
    (ROOT/f'pred{width}.json').write_text(json.dumps(records))
    print('evaluated',width,flush=True)
if __name__=='__main__':
    tr,te,meta=prepare()
    lock=json.loads((ROOT/'lock.json').read_text())
    assert all(sha(ROOT/f)==k for f,k in lock.pop('files').items()) and meta==lock
    eng=Engine(basepath())
    assert len(eng.lm.model.layers)==28
    ids=[eng.tok.encode(k,add_special_tokens=False) for k in ALPH]
    assert all(len(x)==1 for x in ids)
    head=eng.lm.lm_head.weight[[z[0] for z in ids]].detach()
    fit();gc.collect();torch.cuda.empty_cache()
    for width in [80,88,96]:evaluate(width)
    print('finished')

