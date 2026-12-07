"""Binary counterpart of temperature + class-bias calibration; no dummy classes."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold


def check(p):
    p=np.asarray(p,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Expected N x 2 probabilities')
    return p


class BinaryCalibrator:
    def __init__(self,regularization=.1,bias=True):self.regularization=regularization;self.bias=bias
    def fit(self,p,y):
        p=check(p);y=np.asarray(y)
        if y.shape!=(len(p),) or not set(y).issubset({0,1}):raise ValueError('Bad binary labels')
        logodds=np.log(np.clip(p[:,1],1e-12,1))-np.log(np.clip(p[:,0],1e-12,1))
        def loss(v):
            b=v[1] if self.bias else 0.;z=logodds/np.exp(v[0])+2*b
            return np.mean(np.logaddexp(0,z)-y*z)+self.regularization*(v[0]**2+b*b)
        fit=minimize(loss,np.zeros(2 if self.bias else 1),method='L-BFGS-B',
            bounds=[(np.log(.25),np.log(10))]+([(-4,4)] if self.bias else []))
        if not fit.success:raise RuntimeError(fit.message)
        self.temperature_=float(np.exp(fit.x[0]));self.bias_=float(fit.x[1]) if self.bias else 0.
        return self
    def predict_proba(self,p):
        p=check(p)
        odds=np.log(np.clip(p[:,1],1e-12,1))-np.log(np.clip(p[:,0],1e-12,1))
        q=expit(odds/self.temperature_+2*self.bias_)
        return np.column_stack([1-q,q])


def calibrated(pc,yc,pt,reg,bias):
    pc=check(pc);yc=np.asarray(yc);oof=np.empty_like(pc)
    for train,val in StratifiedKFold(5,shuffle=True,random_state=20261206).split(pc,yc):
        oof[val]=BinaryCalibrator(reg,bias).fit(pc[train],yc[train]).predict_proba(pc[val])
    threshold=choose(oof,yc)
    model=BinaryCalibrator(reg,bias).fit(pc,yc)
    return model.predict_proba(pt),threshold,dict(temperature=model.temperature_,bias=model.bias_,threshold=threshold,oof=oof.tolist())


def actions(p,t):
    p=check(p);return np.where(p.max(axis=1)>=t,p.argmax(axis=1),-1)


def choose(p,y):
    candidates=[];y=np.asarray(y)
    for t in list(np.round(np.arange(.5,1.001,.025),3))+[1.01]:
        a=actions(p,t);correct=int(((a>=0)&(a==y)).sum());wrong=int(((a>=0)&(a!=y)).sum())
        if wrong/len(y)<=.3:candidates.append((correct,-wrong,t))
    return float(max(candidates)[2])
