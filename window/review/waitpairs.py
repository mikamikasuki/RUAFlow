from waittest import *
def audit():
    cases=list(population(False))
    # Direct recurrence on a policy yields the same endpoint as the independent forward propagation.
    y=np.array([hold>p[1:] for _,_,_,_,_,_,p,hold in cases]).reshape(10,12,80)
    answers=np.array([v for _,v in items(False)])
    assert np.array_equal(y.ravel(),answers)
    print('Upper bound if frequencies hidden',np.maximum(y.sum(1),12-y.sum(1)).sum())
    i,j=np.triu_indices(12,1)
    diff=y[:,i]!=y[:,j]
    rows=[]
    for z in csv.DictReader((HERE/'timepred.csv').open()):
        v=(np.array(list(z['pred']))=='W').reshape(10,12,80)
        flip=v[:,i]!=v[:,j]
        correct=v[:,i]==y[:,i]
        reverse=(~correct&diff&flip).sum()
        both=(correct&diff&flip).sum()
        records=[]
        for (k,a,x,f,U,R,p,hold),pred in zip(cases,v.reshape(120,80)):
            a*=.001;prob=1-a
            b=np.zeros(81);r=np.zeros_like(b);r[0]=p[0]
            m=np.arange(80);comp=f*prob**(1+m);jump=a*prob**m*(1-np.r_[0.,f[:-1].cumsum()])
            for h in range(1,81):
                b[h]=r[:h]@comp[:h][::-1]+b[:h]@jump[:h][::-1]
                r[h]=prob*r[h-1]+a*b[h-1] if pred[h-1] else p[h]
            assert abs(runpolicy(a*1000,f,p,pred)-b[80])<1e-10
            records.append(b[80])
        rows.append(dict(seed=z['seed'],width=z['width'],correct=(v==y).sum(),both=both,reverse=reverse,unchanged=(diff&~flip).sum(),unneeded=(flip&~diff).sum(),value=np.mean(records)))
    csvout(HERE/'timedirection.csv',rows)
if __name__=='__main__':audit()
