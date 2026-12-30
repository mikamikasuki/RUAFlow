"""Fixed checkpoint evaluation on held-out physical layouts. No optimization."""
from post import *
from peft import PeftModel
from verify_stream import independent_score
import csv

def packed(eng,part,width):
    d=encode(eng,part,CUT,width,32)
    d.update(rr=panel(part),weight=torch.as_tensor(mechanical(part),device='cuda'))
    d.update(y=torch.tensor([SYMBOLS.index(r['y']) for r in d['rr']],device='cuda'))
    for k in ('lens','ix'): d[k]=d[k].cuda()
    return d

