"""RUA V2 analytic sorter. All times integer ms, lengths um. No policy inputs.

scenario(id, family, case) broadcasts numpy arguments. Pass output to
success(s, I, C) or replay(s, I, C, action). Cases K,R,RR,P,A = 0..4.
I and C are completed service times since the first update. Validate message
order, command content, final revision and operation costs in the caller.
Run directly to generate the compact table and independent integration audit.
"""
from pathlib import Path
import json
import time
import numpy as np

N = 131072
ROOT = Path(__file__).resolve().parent
WORKERS = 17
CASES = ('keep', 'reroute', 'twice', 'preplan', 'cancel')
ACTIONS = ('K', 'R', 'A')
CALLS = np.array([1, 5, 7, 3, 1])
SEED = 7931741


def _ticks(d, a, r):
    """Min whole ms to travel d from rest to rest; vmax=a*r."""
    # Round-off guard is below the smallest nonzero fractional gap here.
    return np.ceil(np.where(d <= a*r*r, 2*np.sqrt(d/a), r+d/(a*r))-1e-10).astype(np.int64)


def _ceil(t, step):
    return ((t+step-1)//step)*step


def _home(s, b):
    return b+s['brake_ms']+s['settle_ms']+_ticks(
        (b+s['brake_ms']//2)*s['speed'], s['acc'], s['ramp_ms'])


def scenario(scenario_id, family, case):
    """Stateless layout keyed by (id,family); cases share carriage parameters."""
    return _scenario(scenario_id,family,case,False)


def shared_scenario(scenario_id, family, case):
    """Common receiver window and hardware for all five matched branches."""
    return _scenario(scenario_id,family,case,True)


def _scenario(scenario_id, family, case, shared):
    k, f, c = np.broadcast_arrays(*(np.asarray(x, dtype=np.int64) for x in (scenario_id, family, case)))
    if np.any((k < 0) | (f < 0) | (f > 1) | (c < 0) | (c > 4)):
        raise ValueError('Expected nonnegative layout, family 0..1, case 0..4')
    # Counter mixing with wraparound (SplitMix64 finalizer).
    state = k.astype(np.uint64) ^ np.where(f, 0x6CABA12851756BA7, SEED).astype(np.uint64)
    def draw(lo, hi):
        nonlocal state
        with np.errstate(over='ignore'):
            state = state + np.uint64(0x9E3779B97F4A7C15)
            z = (state ^ (state >> 30))*np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> 27))*np.uint64(0x94D049BB133111EB)
            return lo + ((z ^ (z >> 31)) % (hi-lo+1)).astype(np.int64)

    v = draw(155,220)+50*f
    g = draw(130,263)+14*f
    t = 2*(draw(15,25)+6*f)
    p = draw(9,24)+4*f
    b = draw(9,18)+6*f
    a = draw(13,17)-2*f
    r = draw(46,53)+5*f
    q = draw(3,7)+f
    h = draw(13,25)
    u = draw(22,42)+5*f
    latch = draw(46,75)+5*f
    d = draw(150,220)*1000
    old_d = v*g
    # Length of the receiver's remaining accessible belt, 0.5 mm/ms.
    regime = 2 if shared else c
    belt = np.array([233,402,488,354,133])[regime] + draw(-44,44) + np.array([8,16,16,16,9])[regime]*f
    D = 2*belt
    s = dict(scenario_id=k, family=f, case=c, speed=v, gate_ms=g, brake_ms=t,
             pedal_ms=p, brake_tick_ms=b, acc=a, ramp_ms=r, rail_tick_ms=q,
             settle_ms=h, actuator_ms=u, latch_ms=latch, old_distance_um=old_d,
             new_distance_um=d, belt_mm=belt, deadline_ms=D)
    pre = c == 3
    old = np.where(pre, _ticks(old_d,a,r), g)
    new = _ticks(d,a,r)
    s.update(old_travel_ms=old, new_travel_ms=new, old_finish_ms=old+u)
    # Last allowable launch tick; C must precede that tick.
    M = ((D-new-u)//q)*q
    max_slot = (g-1-t//2)//b
    # Brake AND backtrack time are monotone in the sampled brake tick.
    lo, hi = np.zeros_like(g)-1, max_slot+1
    for _ in range(6):  # max_slot <= 28
        mid = np.maximum(0,(lo+hi)//2)
        allowed = np.where(c==4, mid*b+t+h<=D-u, _home(s,mid*b)<=M)
        lo,hi = np.where(allowed,mid,lo),np.where(allowed,hi,mid)
    last_i = np.maximum(-1, lo*b-p)
    last_c = np.select([c==0,c==4],[np.where(g+u<=D,g-latch,-1),D-u],default=M-1)
    s.update(last_interrupt_ms=np.where((c==0)|pre,-1,last_i),
             last_commit_ms=np.maximum(-1,last_c))
    return s


def success(s, interrupt_ms, commit_ms):
    """Fast native-action timing only. -1 for unused interrupt is accepted."""
    i,c = np.asarray(interrupt_ms), np.asarray(commit_ms)
    return ((0<=c)&(c<=s['last_commit_ms']) &
            ((s['case']==0)|(s['case']==3)|((0<=i)&(i<=c)&(i<=s['last_interrupt_ms']))))


def replay(s, interrupt_ms, commit_ms, action=None):
    """Event replay independent of last_* fields. action 0=K, 1=R/P, 2=A.

    Native action by default. A missed brake crosses into the old chute.
    A late K misses its latch. Mechanical endpoints include late finishes.
    Misplacement means release onto an undesired route, even if late.
    """
    kind = s['case']
    native = np.where(kind==0,0,np.where(kind==4,2,1))
    act = native if action is None else np.asarray(action)
    i,c = np.asarray(interrupt_ms),np.asarray(commit_ms)
    pre = kind==3
    keep = act==0
    abort = act==2
    g,t,p,b,q = (s[x] for x in ('gate_ms','brake_ms','pedal_ms','brake_tick_ms','rail_tick_ms'))
    h,u,D = s['settle_ms'],s['actuator_ms'],s['deadline_ms']
    # Clamp only for computing the hypothetical crossing; missing I never brakes.
    B = _ceil(np.clip(i,0,g)+p,b)
    miss = (~pre)&(~keep)&((i<0)|(B+t//2>=g))
    # First gate passage under partial braking, rounded up to ms.
    passage = np.where((B>=g)|(i<0),g,B+t-np.floor(np.sqrt(np.maximum(0,t*(t-2*(g-B))))).astype(np.int64))
    ready = np.where(pre,0,_home(s,B))
    launch = np.maximum(_ceil(ready,q), (c//q+1)*q)
    rr = launch+s['new_travel_ms']+u
    aa = np.maximum(c,np.where(pre,0,B+t+h))+u
    kk = np.where(pre,(c//q+1)*q,0)+s['old_finish_ms']
    finish = np.where(keep,kk,np.where(miss,passage+u,np.where(abort,aa,rr)))
    valid = (c>=0)&(keep|pre|((i>=0)&(i<=c)))
    latched = (~keep)|pre|(c+s['latch_ms']<=g)
    wrong = ((keep|miss)&(kind!=0)) | ((act==1)&(~miss)&(native!=1))
    return dict(finish_ms=finish, misplaced=wrong, missed_brake=miss,
                late=finish>D, success=(native==act)&valid&latched&(~miss)&(finish<=D))


def service(s, call_ms=80):
    """First interrupt after one call, final completion after n serial calls."""
    return success(s,call_ms,CALLS[s['case']]*call_ms)


