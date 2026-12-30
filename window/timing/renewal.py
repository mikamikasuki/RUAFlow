import numpy as np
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

def cases():
    for k in range(12,29,4):
        for a in [.015,.035]:
            for x in range(2,47,4):
                f=np.zeros(80); f[[k-1,39,79-k]]=np.array([x,100-2*x,x])*.01
                U,R,p=discrete_values(4,a,f)
                delta=(1-a)*R[:-1,-1]+a*U[:-1,-1]-p[1:]
                yield k,a,x,f,U,R,p,delta
def one(a,f,p,pred):
    t=np.arange(80);comp=f*(1-a)**(1+t)
    jump=a*(1-a)**t*(1-np.r_[0.,f[:-1].cumsum()])
    start=np.zeros(81);start[80]=1
    ready=np.zeros(81);value=0
    for h in range(80,0,-1):
        if pred[h-1]:
            ready[h-1]+=(1-a)*ready[h]
            start[h-1]+=a*ready[h]
        else:value+=p[h]*ready[h]
        start[:h][::-1]+=start[h]*jump[:h]
        ready[:h][::-1]+=start[h]*comp[:h]
    return ready[1:],value+p[0]*ready[0]
