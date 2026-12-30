import numpy as np,csv
from pathlib import Path
def score(d,p):
    ok=(p==d['y']).cpu().numpy().reshape(-1,17)
    path=np.array([x.all(axis=1) for x in np.split(ok,[1,6,13,16],axis=1)]).T
    timely=path&d['weight'].cpu().numpy().astype(bool)
    return dict(acc=round(ok.mean().item(),5),keep=int(ok[:,0].sum()),interrupt=int(ok[:,1].sum()),review=int(ok[:,[3,8]].all(1).sum()),pair=int(ok[:,[0,1,2,3,8]].all(1).sum()),paths=int(path.sum()),all_paths=int(path.all(1).sum()),joint=int(timely.sum()),both=int(timely.all(1).sum()),bound=int(d['weight'].sum()),**{'c'+str(i):int(timely[:,i].sum()) for i in range(5)})
def write(path,rows):
    with Path(path).open('w',newline='') as f:
        wr=csv.DictWriter(f,rows[0]);wr.writeheader();wr.writerows(rows)
