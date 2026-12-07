"""CPU classical decoder baselines; all learned transforms fit training only."""
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.covariance import oas
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from mne.decoding import CSP
from .eeg import make_decoder

class LogCovariance(BaseEstimator,TransformerMixin):
    """OAS covariance, trace-normalization, log-Euclidean upper triangle.

    This is not affine-invariant Riemannian tangent-space adaptation.
    """
    def fit(self,X,y=None):
        self.n_channels_=X.shape[1]; return self
    def transform(self,X):
        out=[]
        for epoch in X:
            cov,_=oas(epoch.T)
            cov=cov/max(np.trace(cov),1e-30)
            values,vectors=np.linalg.eigh(cov)
            log=(vectors*np.log(np.maximum(values,1e-12)))@vectors.T
            i,j=np.triu_indices(len(cov))
            out.append(log[i,j]*np.where(i==j,1,np.sqrt(2)))
        return np.array(out)

class FilterBankCSP(BaseEstimator,TransformerMixin):
    def __init__(self,bands=((8,12),(12,18),(18,26)),n_components=4):
        self.bands=bands; self.n_components=n_components
    def _bands(self,X):
        # Extra causal band filters restart at the beginning of each 2 s window.
        return [sosfilt(butter(3,band,btype='bandpass',fs=160,output='sos'),X,axis=-1) for band in self.bands]
    def fit(self,X,y):
        self.filters_=[CSP(n_components=self.n_components,reg=.1,log=True,norm_trace=False).fit(x,y)
                       for x in self._bands(X)]
        return self
    def transform(self,X):
        return np.concatenate([csp.transform(x) for csp,x in zip(self.filters_,self._bands(X))],axis=1)

def research_decoder(name):
    if name=='csp': return make_decoder('csp')
    if name=='logcov':
        return make_pipeline(LogCovariance(),StandardScaler(),LogisticRegression(C=1,max_iter=1000,random_state=0))
    if name=='fbcsp':
        return make_pipeline(FilterBankCSP(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    raise ValueError(name)
