"""Score every branch from frozen token outputs. Check motion two ways."""
from speed import *
from collections import Counter
R=routes()[768:]
def trace(r,g,calls):
    # Direct velocity at the entrance, integrating the acceleration segment.
    u,v=SPEED[r['a']],SPEED[g]
    dx=max(0.,r['distance']-u*.08*calls)
    at_gate=(min(v,math.sqrt(u*u+2*r['acc']*dx)) if v>=u else max(v,math.sqrt(max(0.,u*u-2*r['acc']*dx))))
    ok=abs(at_gate-v)<1e-12
    assert ok==feasible(r,g,calls)
    return ok
def score(d,full):
    bs=[]
    for j,r in enumerate(R):
        p=d['pred'][14*j:14*j+14]
        a,b,c,z=[r[k] for k in 'abcd']
        out=dict(seed=d['seed'],arm=d['arm'],width=d['width'],route=r['i'])
        for k in [0,1]:
            u=p[7*k:7*k+7];g=[b,c][k]
            for f,i in zip('abcd',[a,b,c,z]):
                key=f'h{k}{f}';good=i==g
                out[key]=int(u[i]==('K' if good else 'I'))
                ok=trace(r,g,5 if good else 7)
                out[key+'_phys']=int(ok)
                strict=out[key] and (good or u[4]==str(g)) and u[g]=='K' and u[5:7]=='RE'
                out[key+'_seq']=int(strict)
                out[key+'_success']=int(strict and ok)
        keys=['h'+str(k)+f for k in range(2) for f in 'abcd']
        out['all8']=int(all(out[q+'_success'] for q in keys))
        out['all_seq']=int(all(out[q+'_seq'] for q in keys))
        out['all_legal']=int(all(out[q+'_phys'] for q in keys))
        out['all_review']=int(all(out[q] for q in keys))
        out['n_success']=sum(out[q+'_success'] for q in keys)
        out['n_legal']=sum(out[q+'_phys'] for q in keys)
        out['h0c_keep']=int(p[c]=='K')
        bs.append(out);full.append(out)
    return {k:(bs[0][k] if k in ['seed','arm','width'] else sum(r[k] for r in bs)) for k in bs[0] if k!='route'}
def save(name,t):
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(t[0]));w.writeheader();w.writerows(t)
if __name__=='__main__':
    arr=[];full=[]
    for width in [80,88,96]:
        rec=json.loads((ROOT/f'pred{width}.json').read_text())
        assert set((d['arm'],d['seed']) for d in rec)==set(itertools.product(['h1','h0'],SEEDS)) and len(rec)==6
        for d in rec:
            assert len(d['pred'])==5376 and d['width']==width
            ck=ROOT/'fits'/('%s_%s'%(d['seed'],d['arm']))
            if (ck/'adapter_model.safetensors').exists(): assert d['model']==sha(ck/'adapter_model.safetensors')
            a=score(d,full);arr.append(a)
            print(width,a['seed'],a['arm'],*(a[k] for k in ['h0b','h0c','h1b','h1c','all_review','all_seq','all8','all_legal','n_success','n_legal']))
        for arm in ['h1','h0']:
            print(width,arm,'total',*(sum(a[k] for a in arr if a['width']==width and a['arm']==arm) for k in ['h0b','h0c','h1b','h1c','all_review','all_seq','all8','all_legal','n_success','n_legal','h0c_keep']))
    save('scores.csv',arr);save('routes.csv',full)

