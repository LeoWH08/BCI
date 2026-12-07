"""Causal filtering and synchronous, cue-timed replay. Labels never enter decoding."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import mne
from scipy.signal import butter, sosfilt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from mne.decoding import CSP

LABELS = ['left_hand', 'right_hand', 'both_hands', 'both_feet']
COMMANDS = ['red', 'blue', 'green', 'home']
RUNS = (4,6,8,10,12,14)
ENDS = (400,480,560,640)  # 2 s windows ending at 2.5, 3, 3.5, 4 s
CHANNELS = ('FC3','FC1','FCZ','FC2','FC4','C3','C1','CZ','C2','C4','CP3','CP1','CPZ','CP2','CP4')

@dataclass
class Trial:
    run: int
    index: int
    onset: float
    label: int  # evaluator only
    eeg: np.ndarray  # causal filtered 4 seconds, channels x time

class CausalFilter:
    def __init__(self, channels, sfreq=160):
        self.sos = butter(4,[8,30],btype='bandpass',fs=sfreq,output='sos')
        self.zi = np.zeros((len(self.sos),channels,2))
    def push(self, chunk):
        if chunk.ndim != 2 or not np.isfinite(chunk).all():
            raise ValueError('Expected finite channels x samples')
        out,self.zi = sosfilt(self.sos,chunk,axis=-1,zi=self.zi)
        return out

def load_trials(data=Path('data'), subject=1):
    mne.set_log_level('ERROR')
    trials=[]
    for run in RUNS:
        path=Path(data)/f'S{subject:03d}'/f'S{subject:03d}R{run:02d}.edf'
        raw=mne.io.read_raw_edf(path,preload=True,verbose=False)
        if raw.info['sfreq'] != 160:
            raise ValueError('This protocol expects 160 Hz')
        names=[n.strip('.').upper() for n in raw.ch_names]
        picks=[names.index(n) for n in CHANNELS]
        x=raw.get_data(picks=picks)
        # Filtering by 0.1 s chunks is equivalent to a causal online filter.
        filt=CausalFilter(len(picks))
        filtered=np.concatenate([filt.push(x[:,i:i+16]) for i in range(0,x.shape[1],16)],axis=1)
        idx=0
        for ann in raw.annotations:
            if ann['description'] not in ('T1','T2') or ann['duration'] < 4:
                continue
            label=int(ann['description'][1])-1 + (0 if run in (4,8,12) else 2)
            start=int(round(ann['onset']*160))
            epoch=filtered[:,start:start+640]
            if epoch.shape[1] == 640:
                trials.append(Trial(run,idx,float(ann['onset']),label,epoch)); idx+=1
    return trials

class LogPower(BaseEstimator,TransformerMixin):
    def fit(self,X,y=None): return self
    def transform(self,X): return np.log(np.maximum(np.var(X,axis=-1),1e-20))

def make_decoder(name):
    if name=='csp':
        return make_pipeline(CSP(n_components=6,reg=.1,log=True,norm_trace=False),
                             LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    if name=='power':
        return make_pipeline(LogPower(),StandardScaler(),LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto'))
    raise ValueError(name)

def training_arrays(trials):
    return (np.stack([t.eeg[:,e-320:e] for t in trials for e in ENDS]),
            np.array([t.label for t in trials for _ in ENDS]))

class ReplayDecoder:
    """Consumes only signal chunks, emits probability vectors at fixed times."""
    def __init__(self,model):
        self.model=model; self.buffer=np.empty((len(CHANNELS),0)); self.next=0
    def push(self,chunk):
        if chunk.ndim!=2 or chunk.shape[0]!=len(CHANNELS) or not np.isfinite(chunk).all():
            raise ValueError('Invalid EEG chunk')
        self.buffer=np.concatenate((self.buffer,chunk),axis=-1)
        outputs=[]
        while self.next<len(ENDS) and self.buffer.shape[1]>=ENDS[self.next]:
            end=ENDS[self.next]
            prob=self.model.predict_proba(self.buffer[None,:,end-320:end])[0]
            outputs.append((end/160,prob)); self.next+=1
        return outputs

class CommandGate:
    """Two consecutive confident predictions, at most one action per cued trial."""
    def __init__(self,threshold=.65, confirmations=2):
        if not 0 <= threshold <= 1 or confirmations<1: raise ValueError('Invalid gate')
        self.threshold=threshold; self.confirmations=confirmations
        self.previous=None; self.count=0; self.sent=False
    def update(self,prob):
        prob=np.asarray(prob)
        if prob.shape!=(4,) or not np.isfinite(prob).all() or np.any(prob<0) or not np.isclose(prob.sum(),1):
            self.previous=None; self.count=0; return None
        if self.sent: return None
        label=int(prob.argmax())
        if prob[label]<self.threshold:
            self.previous=None; self.count=0; return None
        self.count=self.count+1 if label==self.previous else 1
        self.previous=label
        if self.count>=self.confirmations:
            self.sent=True; return COMMANDS[label]
        return None

def decode_trial(model,eeg,threshold=.65):
    replay=ReplayDecoder(model); gate=CommandGate(threshold)
    windows=[]; command=None; latency=None
    for i in range(0,eeg.shape[1],16):
        for sec,prob in replay.push(eeg[:,i:i+16]):
            accepted=gate.update(prob)
            if accepted is not None: command=accepted; latency=sec
            windows.append(dict(time_s=sec,probabilities=prob.tolist(),prediction=int(prob.argmax()),command=accepted))
    mean=np.mean([w['probabilities'] for w in windows],axis=0)
    return dict(prediction=int(mean.argmax()),command=command,latency_s=latency,windows=windows)
