"""Trial-level split-conformal prediction; no guarantee under arbitrary run shift."""
import math
import numpy as np


def probabilities(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]!=4 or not np.isfinite(p).all() or np.any(p<0) or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Expected N x 4 finite probability rows')
    return p


class IntentSet:
    def __init__(self,alpha=.2):
        if not 0<alpha<1: raise ValueError('alpha must be in (0,1)')
        self.alpha=alpha
    def fit(self,p,y):
        p=probabilities(p); y=np.asarray(y)
        if y.shape!=(len(p),) or len(p)==0 or not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>3)):
            raise ValueError('Invalid calibration labels')
        self.scores_=1-p[np.arange(len(y)),y]
        self.rank_=math.ceil((len(y)+1)*(1-self.alpha))
        self.q_=float(np.sort(self.scores_)[self.rank_-1]) if self.rank_<=len(y) else float('inf')
        self.n_=len(y)
        return self
    def predict(self,p):
        if not hasattr(self,'q_'): raise RuntimeError('Fit calibration split first')
        return (1-probabilities(p))<=self.q_
    def actions(self,p,feasible=None):
        sets=self.predict(p)
        # Never renormalize, intersect, or substitute an alternative intent.
        actions=np.where(sets.sum(axis=1)==1,sets.argmax(axis=1),-1)
        if feasible is not None:
            feasible=np.asarray(feasible,dtype=bool)
            if feasible.shape!=sets.shape: raise ValueError('Feasibility must have shape N x 4')
            chosen=actions>=0
            actions[chosen & ~feasible[np.arange(len(actions)),np.maximum(actions,0)]]=-1
        return actions
