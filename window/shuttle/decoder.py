"""Exact frozen-prefix reuse for Qwen3 fine tuning. Each fit starts from the original model."""
import os,sys,gc,math,time,json
from stream import *
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
def make(eng,ids,first,end):
    m=eng.lm.model
    assert not m.has_sliding_layers
    x=m.embed_tokens(ids) if first==0 else ids
    pos=torch.arange(x.shape[1],device=x.device)[None]
    rot=m.rotary_emb(x,pos)
    for j in range(first,end):
        x=m.layers[j](x,attention_mask=None,position_embeddings=rot,position_ids=pos,use_cache=False)
    return x
def logits(eng,h,lens,cut,head):
    m=eng.lm.model
    x=make(eng,h,cut,len(m.layers))
    out=m.norm(x[torch.arange(len(x),device=x.device),lens-1])
    return F.linear(out,head).float()
def file(p,cut,width):return HERE/f'_trace_{p}_{cut}_{width}.pt'
def encode(eng,p,cut,width=80,bs=32):
    rr=panel(p)
    index=list(dict.fromkeys(r['text'] for r in rr))
    inv={s:i for i,s in enumerate(index)}
    tt=eng.tok(index,add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=width)
    assert eng.tok.padding_side=='right' and tt.input_ids.size(1)==width
    lens=tt.attention_mask.sum(1)
    n=len(index)
    print('encode',p,n,cut,width,flush=True)
    inp=tt.input_ids.cuda()
    start=time.time()
    with torch.no_grad():
        h=torch.empty(n,width,eng.lm.config.hidden_size,dtype=torch.bfloat16,device='cuda')
        for i in range(0,n,bs):
            u=inp[i:i+bs]
            x=make(eng,u,0,cut)
            if not i:
                reference=eng.lm.model(input_ids=u,use_cache=False).last_hidden_state
                out=eng.lm.model.norm(make(eng,x,cut,len(eng.lm.model.layers)))
                print('prefix error',(reference-out).abs().max().item())
                assert torch.equal(reference,out)
            h[i:i+bs]=x
        print('elapsed',time.time()-start,'MiB',torch.cuda.max_memory_allocated()>>20)
        data=dict(h=h,lens=lens,ix=torch.tensor([inv[r['text']] for r in rr]),key=hashlib.sha256('\n'.join(index).encode()).hexdigest())
    return data
def store(eng,p,cut,width=80,bs=32):
    data=encode(eng,p,cut,width,bs)
    path=file(p,cut,width)
    h=data.pop('h')
    data['blocks']=len(h.split(1440))
    for j,v in enumerate(h.split(1440)):
        block=path.with_suffix(f'.{j}.pt')
        torch.save(v.cpu().contiguous(),block)
        assert torch.equal(torch.load(block,map_location='cuda',weights_only=True),v)
    torch.save(data,path)
def get(p,cut,width=80):
    payload=torch.load(file(p,cut,width),map_location='cuda',weights_only=True)
    if 'blocks' in payload:
        chunks=[torch.load(file(p,cut,width).with_suffix(f'.{j}.pt'),map_location='cuda',weights_only=True) for j in range(payload.pop('blocks'))]
        payload['h']=torch.cat(chunks) if len(chunks)>1 else chunks[0]
        del chunks
        torch.cuda.empty_cache()
    rr=panel(p)
    unique=list(dict.fromkeys(r['text'] for r in rr))
    assert payload['key']==hashlib.sha256('\n'.join(unique).encode()).hexdigest()
    assert [unique[i] for i in payload['ix'].tolist()]==[r['text'] for r in rr]
    payload['rr']=rr;payload['weight']=torch.tensor(mechanical(p),device='cuda',dtype=torch.float32)
    payload['y']=torch.tensor([SYMBOLS.index(r['y']) for r in rr],device='cuda')
    return payload
if __name__=='__main__':
    from engine import Engine
    eng=Engine(getpaths())
    print(eng.lm.config.num_hidden_layers)
    for part in sys.argv[3:]:store(eng,part,int(sys.argv[1]),int(sys.argv[2]))

