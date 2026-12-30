"""Second controlled training experiment on alternative pending proposals."""
from heldout import *
import corners,post
from study import SEEDS,key
from physics import shared_scenario
from verify_stream import parse,answer
BUDGETS=[128,192,256,384]

@torch.no_grad()
def extra_keys(eng,rows,bs=32):
    tt=eng.tok([r['text'] for r in rows],add_special_tokens=False,return_tensors='pt',padding='max_length',max_length=80)
    h=torch.cat([make(eng,k.cuda(),0,CUT) for k in tt.input_ids.split(bs)])
    return h,tt.attention_mask.sum(1).cuda()

