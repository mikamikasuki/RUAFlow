"""Independent timing checks from the supplied experimental specification.
Run with Python 3 + NumPy. Outputs 144 design cells to stdout as CSV.
Diagnostics on stderr. No model calls, no manuscript or original data edits.

The finite-address objective accepts any command matching the target at D.
Every pre-release update invalidates the ready/action job and restarts service.
On a tie, an update precedes job completion. A controller may hold a ready job.
The target changes uniformly to a different address. Future service draws are iid.
This reconstruction does not use or verify the separate GPT request records.
"""
import csv, sys
from math import exp, log
from statistics import NormalDist
import numpy as np

def uniform_four(w,dt):
    # First-arrival conditioning, constant service. A new job starts at time zero.
    # F(y): immediate-policy probability with W + y seconds to last release.
    # F(y)=exp(-aW)*p(tail+y)+int_0^min(y,W) a*exp(-ax)*F(y-x) dx.
    # Integrate after multiplying by exp(ay), using a cumulative trapezoid.
    d,tau,a=6.,.27,.30
    h=d-tau
    assert h>=2*w
    n,m=round((h-w)/dt),round(w/dt)
    def match(x):
        return .25+.75*exp(-4*a*x/3)
    integral=[0.]*(n+1)
    value=exp(-a*w)*match(tau)
    for i in range(1,n+1):
        b=exp(a*(i*dt-w))*match(tau+i*dt)
        v=(b+a*(integral[i-1]+dt*value/2-integral[max(0,i-m)]))/(1-a*dt/2)
        integral[i]=integral[i-1]+dt*(value+v)/2
        value=v
    # At g=H-W there is an atom of ready jobs of mass exp(-aW).
    # Subsequent readies on (g,H] have density a*exp(-aW).
    integral_match=w/4+.75*exp(-4*a*tau/3)*(1-exp(-4*a*w/3))/(4*a/3)
    gate=exp(-a*w)*(match(tau+w)+a*integral_match)
    return np.array([exp(-a*(h-w))*value,gate])

def latency_laws(n):
    def discrete(*items):
        d=np.zeros(n)
        for w,prob in items:
            d[w-1]=prob
        return d
    def cdf(t):
        return NormalDist().cdf(log(t/40)/.60) if t else 0.
    return dict(fixed=discrete((40,1.)),two_point=discrete((20,.5),(60,.5)),
                long_tail=discrete((32,.9),(112,.1)),
                lognormal_ceil=np.diff([cdf(t) for t in range(n+1)]))

def discrete_values(addresses,a,pmf):
    # Column k releases a ready job iff the remaining time h<=k.
    # Last column is Bellman optimal. Entries are probabilities.
    n=len(pmf)
    h=np.arange(n+1)
    p=(1+(addresses-1)*(1-a*addresses/(addresses-1))**(h+7))/addresses
    complete=pmf*(1-a)**h[1:]
    change=a*(1-a)**h[:-1]*(1-np.r_[0.,pmf.cumsum()[:-1]])
    R=np.zeros((n+1,n+2))
    U=np.zeros_like(R)
    R[0]=p[0]
    for j in range(1,n+1):
        hold=(1-a)*R[j-1]+a*U[j-1]
        R[j,:j]=hold[:j]
        R[j,j:-1]=p[j]
        R[j,-1]=max(p[j],hold[-1])
        U[j]=complete[:j][::-1]@R[:j]+change[:j][::-1]@U[:j]
    assert np.min(U[:,-1]-U[:,:-1].max(1))>-1.e-12
    return U,R,p

def check():
    slow,fast=[uniform_four(w,.0001) for w in [2.501,1.556]]
    for w,v in zip([2.501,1.556],[slow,fast]):
        assert np.max(abs(v-uniform_four(w,.001)))<1.e-7
    print("Uniform four addresses. Slow and fast [immediate,gate], interaction pp",
          slow,fast,100*np.diff(fast-slow)[0],file=sys.stderr)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['law','addresses','jump_probability','horizon_ticks','immediate_pct',
                  'fixed_40_pct','best_gate_pct','dynamic_pct','best_gate_loss_pp',
                  'fixed_40_loss_pp','smallest_best_gate_ticks'])
    allrows=[]
    expected=[[42.886,52.398,53.156,53.156],[42.251,51.247,54.350,54.353],
              [41.393,51.755,54.081,54.081],[40.520,47.750,49.718,49.718]]
    for i,(law,pmf) in enumerate(latency_laws(200).items()):
        group=[]
        for n in [2,4,8,16]:
            for a in [.005,.015,.035]:
                U,R,p=discrete_values(n,a,pmf)
                if n==4 and a==.015 and law!='lognormal_ceil':
                    assert abs(np.arange(1,201)@pmf-40)<1.e-10
                    h=30
                    wait=(1-a)*R[h-1,-1]+a*U[h-1,-1]
                    assert abs(max(p[h],wait)-R[h,-1])<1.e-12
                    print(law,'h=30, release vs wait then optimize, %',100*p[h],100*wait,file=sys.stderr)
                for H in (80,140,200):
                    r=U[H]*100
                    best=max(r[:-1])
                    cols=[r[200],r[40],best,r[-1],r[-1]-best,r[-1]-r[40]]
                    out.writerow([law,n,a,H,*[round(y,10) for y in cols],
                                  int(np.flatnonzero(r[:-1]>=best-1.e-10)[0])])
                    group.append(cols)
                    allrows.append(r)
        avg=np.mean(group,axis=0)[:4]
        assert np.allclose(avg,expected[i],rtol=0,atol=.0005001)
        print(law,avg,file=sys.stderr)
    y=np.array(allrows)
    gap=y[:,-1]-y[:,:-1].max(1)
    print('within 1e-8 pp, max gate loss pp, worst fixed 40 loss pp',
          (abs(gap)<1.e-8).sum(),gap.max(),(y[:,-1]-y[:,40]).max(),file=sys.stderr)
    mean=y.mean(0)
    print('equal cells, best common gate and success %, per-cell gate %, DP %',
          mean[:-1].argmax(),mean[:-1].max(),y[:,:-1].max(1).mean(),mean[-1],file=sys.stderr)

if __name__=='__main__':
    check()

