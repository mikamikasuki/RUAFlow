"""Price the four crossed reviews. Precompute peaks with mechanics alone. Then evaluate fixed responses."""
from history import *
from physics import shared_scenario,replay
def peaks(primary=True):
    rows=list(csv.DictReader(open(OLD/'endpoint_curve.csv')))
    out=[]
    for f in [0,1]:
        raw=[z for z in rows if int(z['family'])==f]
        assert [int(z['ms']) for z in raw]==list(range(201))
        s,l=np.array([[int(z['short']),int(z['long'])] for z in raw]).T/131072.
        for p in (.01,.05,.1,.25,.5):
            delta=.5*np.minimum(p*l,(1-p)*(s-l))
            j=int(delta.argmax())
            out.append(dict(profile=f,invalid=p,prediction=j,ideal_gap_pp=100*delta[j]))
    if primary:csvout(HERE/'prediction.csv',out)
    return out
def run():
    z=peaks(False)
    assert [list(map(str,row.values())) for row in z]==list(csv.reader((HERE/'prediction.csv').open()))[1:]
    pred=list(csv.DictReader((HERE/'pred80.csv').open()))
    rows=setup()
    vals=[]
    for q in pred:
        if q['arm']!='square':continue
        seq=np.array(list(q['pred'])).reshape(COUNT,2,7)
        success=[]
        for i in range(COUNT):
            b,c=rows[i*17]['b'],rows[i*17]['c']
            for j,(good,bad) in enumerate(((b,c),(c,b))):
                x=seq[i,j]
                quick=''.join(x[[good,5,6]])=='KRE'
                redo=quick and ''.join(x[[bad,4]])=='I'+str(good)
                success.append([quick,redo])
        vals.append(np.mean(success,0))
    assert len(vals)==7
    u,v=np.mean(vals,0)
    print('conditional quality',u,v)
    curves=[]
    for f in (0,1):
        sc=shared_scenario(np.arange(6700000,6831072),f,1)
        def curve(n):
            cap=np.minimum(sc['last_interrupt_ms'],sc['last_commit_ms']//n)
            return 1-np.searchsorted(np.sort(cap),np.arange(201))/len(cap)
        s,l=curve(5),curve(7)
        for i in z:
            if i['profile']!=f:continue
            p,j=i['invalid'],i['prediction']
            for n,rate in [(5,s),(7,l)]:
                assert replay(sc,j,n*j)['success'].mean()==rate[j]
            gap=.5*np.minimum(p*l,(1-p)*(s-l))
            J=(1-p)*s+p*l
            A=J-gap
            learned=(1-p)*u*s+p*v*l
            i.update(observed_ideal=int(gap.argmax()),observed_peak=int((learned-A).argmax()),gain_pp=100*(learned-A)[j],policy=learned[j],additive=A[j],joint=J[j])
            for t in range(201):
                curves.append(dict(profile=f,p=p,t=t,ideal=gap[t],gain=(learned-A)[t]))
            for t in (j,80,100):
                def reward(a):
                    return sum((1-p)*(s[t] if b else l[t])/2 if k in [0,3] else (0 if b else p*l[t]/2) for k,b in enumerate(a))
                assert abs(A[t]-max(reward([a>x,b>x,a>y,b>y]) for a,b,x,y in itertools.permutations(range(4))))<1e-10
    csvout(HERE/'weighted.csv',z)
    csvout(HERE/'curve.csv',curves)
if __name__=='__main__':
    if 'predict' in sys.argv:print(peaks())
    if 'score' in sys.argv:run()
