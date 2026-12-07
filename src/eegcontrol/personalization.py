"""Small-data, per-user calibration of trial-level decoder probabilities."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from sklearn.model_selection import StratifiedKFold


def checked(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]!=4 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Expected N x 4 probability rows')
    return p


class PersonalCalibrator:
    """Temperature plus centered class bias; no class prior or run ID at inference."""
    def __init__(self, regularization=.1, bias=True):
        self.regularization=regularization
        self.bias=bias

    def fit(self,p,y):
        p=checked(p); y=np.asarray(y)
        if len(y)!=len(p) or len(y)==0 or not np.issubdtype(y.dtype,np.integer) or (y<0).any() or (y>3).any():
            raise ValueError('Invalid labels')
        logs=np.log(np.clip(p,1e-12,1))
        def objective(v):
            b=v[1:]-v[1:].mean() if self.bias else np.zeros(4)
            logits=logs/np.exp(v[0])+b
            loss=np.mean(logsumexp(logits,axis=1)-logits[np.arange(len(y)),y])
            return loss+self.regularization*(v[0]**2+np.mean(b**2))
        init=np.zeros(5 if self.bias else 1)
        fit=minimize(objective,init,method='L-BFGS-B',bounds=[(np.log(.25),np.log(10))]+([(-4,4)]*4 if self.bias else []))
        if not fit.success: raise RuntimeError(f'Calibration optimization failed: {fit.message}')
        self.temperature_=float(np.exp(fit.x[0]))
        self.bias_=fit.x[1:]-fit.x[1:].mean() if self.bias else np.zeros(4)
        return self

    def predict_proba(self,p):
        p=checked(p)
        return softmax(np.log(np.clip(p,1e-12,1))/self.temperature_+self.bias_,axis=1)


def crossfit(p,y,regularization=.1,bias=True):
    """Trial-level OOF calibration scores for selecting the user's gate.

    Fit full calibrator only after OOF predictions. Splits never cut EEG windows.
    OOF threshold selection is still small-sample heuristic, not a risk guarantee.
    """
    p=checked(p); y=np.asarray(y)
    if np.bincount(y,minlength=4).min()<5:
        raise ValueError('Need at least five calibration trials per class')
    oof=np.empty_like(p); folds=[]
    for train,val in StratifiedKFold(5,shuffle=True,random_state=20261206).split(p,y):
        model=PersonalCalibrator(regularization,bias).fit(p[train],y[train])
        oof[val]=model.predict_proba(p[val])
        folds.append(dict(train=train.tolist(),validation=val.tolist()))
    model=PersonalCalibrator(regularization,bias).fit(p,y)
    return model,oof,folds


def actions(p,threshold):
    p=checked(p)
    return np.where(p.max(axis=1)>=threshold,p.argmax(axis=1),-1)


def choose_threshold(p,y,risk_budget=.30):
    p=checked(p); y=np.asarray(y)
    candidates=[]
    for threshold in list(np.round(np.arange(.25,1.001,.025),3))+[1.01]:
        a=actions(p,threshold)
        correct=int(((a>=0)&(a==y)).sum()); wrong=int(((a>=0)&(a!=y)).sum())
        if wrong/len(y)<=risk_budget:
            candidates.append((correct,-wrong,float(threshold)))
    return max(candidates)[2]
