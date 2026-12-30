"""Event-level workload and empirical optimum. One draft per stream, independent of layout ID.
Each cache sample is paired with one physical draw per profile. Every policy is evaluated on the
same draws. Cross with all test message layouts by summing the four distinct sufficient counts.
"""
from cache import *
def generate(T):
    gen=np.random.default_rng(3746251)
    N=131072
    cached=(gen.random(N)<.3).astype(int)
    age=gen.random(N)*T
    state=cached.copy(); at=np.zeros(N); idx=np.arange(N)
    while len(idx):
        at[idx]+=gen.exponential(1/np.where(state[idx]==0,.15,.35))
        idx=idx[at[idx]<age[idx]]
        state[idx]=1-state[idx]
    return state*2+cached
def dataset():
    raw=init()
    goal=np.array([[r['b'],r['c']] for r in raw[::17]])
    idx=np.arange(len(raw)//17)[:,None]
    if not (HERE/'producer_predictions.csv').exists():return []
    out=[]
    for row in csv.DictReader((HERE/'producer_predictions.csv').open()):
        x=np.array(list(row['pred'])).reshape(COUNT,2,7)
        h=np.arange(2)[None,:]
        keep=(x[idx,h,goal]=='K')
        wrong=x[idx,h,goal[:,::-1]]
        common=keep & (x[:,:,5]=='R') & (x[:,:,6]=='E')
        repaired=common & (wrong=='I') & (x[:,:,4]==goal.astype(str))
        ok=np.array([common[:,0],repaired[:,0],repaired[:,1],common[:,1]])
        out.append([row['width'],row['arm'],int(row['seed']),ok.mean(1),keep.mean(0), (wrong=='I').mean(0)])
    return out
def evalall():
    preds=dataset()
    rows=[]; tables=[]; summ=[]
    est=forecast()
    assert [list(map(str,d.values())) for d in est]==list(csv.reader((HERE/'cache_forecast.csv').open()))[1:]
    for f in (0,1):
        sc=shared_scenario(np.arange(8700000,8831072),f,1)
        for period in PERIODS:
            tstar=next(r['time'] for r in est if r['profile']==f and r['T']==period)
            g=generate(period)
            n=len(g)
            cnt=np.bincount(g,minlength=4)
            def curve(k):
                end=np.minimum(sc['last_interrupt_ms'],sc['last_commit_ms']//k)
                for t in [tstar,80]:
                    assert np.array_equal(end>=t,replay(sc,t,k*t)['success'])
                return np.stack([cnt[q]-np.searchsorted(np.sort(end[g==q]),np.arange(201)) for q in range(4)])
            S,L=curve(5),curve(7)
            edge=np.stack([S[0]-L[0],L[1],L[2],S[3]-L[3]])
            valid=np.stack([S[0],L[1],L[2],S[3]])
            oracle=valid.sum(0)
            additive=oracle-edge.min(0)
            orders=np.array([[a>c,a>d,b>c,b>d] for a,b,c,d in itertools.permutations(range(4))])
            loss=np.not_equal(orders,[1,0,0,1])@edge
            assert np.array_equal(additive,oracle-loss.min(0))
            replayall=L.sum(0)
            unconditional=S[[0,3]].sum(0)
            tables.append(dict(f=f,T=period,BB=cnt[0],BC=cnt[1],CB=cnt[2],CC=cnt[3],wrong=cnt[1]+cnt[2],
                tstar=tstar,empirical=int(edge.min(0).argmax()),retaining=100*unconditional[tstar]/n,rewrite=100*replayall[tstar]/n,
                additive=100*additive[tstar]/n,joint=100*oracle[tstar]/n))
            for width in ('80','88','96'):
                for arm in ('square','triplet'):
                    curves=[]; gain_at=[]; false=[]; rej=[]
                    for wd,ar,seed,ok,keep,reject in preds:
                        if width!=wd or ar!=arm:continue
                        gain=(ok@valid-additive)*100/n
                        err=100*(1-keep@cnt[[0,3]]/(cnt[0]+cnt[3]))
                        rejected=100*reject@cnt[[1,2]]/(cnt[1]+cnt[2])
                        curves.append(gain);gain_at.append(gain[tstar]);false.append(err);rej.append(rejected)
                        rows.append(dict(profile=f,T=period,width=wd,arm=arm,seed=seed,tstar=tstar,
                            observed=int(gain.argmax()),gain_pp=gain[tstar],wrong_action_pct=err,rejection_pct=rejected,delivery_pct=100*(ok@valid)[tstar]/n))
                    if len(curves)==7:
                        v=np.mean(curves,0)
                        summ.append(dict(profile=f,T=period,width=width,arm=arm,tstar=tstar,observed=int(v.argmax()),gain_pp=v[tstar],
                            success=v[tstar]+100*additive[tstar]/n,gain80=v[80],success80=v[80]+100*additive[80]/n,min_gain=min(gain_at),
                            wins=int(np.sum(np.array(gain_at)>0)),valid_error=np.mean(false),reject=np.mean(rej),regret=v.max()-v[tstar]))
    csvout(HERE/'cache_draws.csv',tables)
    if summ:
        csvout(HERE/'cache_means.csv',summ)
        csvout(HERE/'cache_seeds.csv',rows)
        for z in summ:
            if z['width']=='80':print(z['arm'],z['profile'],z['T'],z['tstar'],z['observed'],round(z['gain_pp'],3),round(z['success'],3),z['wins'])
if __name__=='__main__':evalall()
