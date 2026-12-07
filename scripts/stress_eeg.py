"""Synthetic sensor drift sensitivity; no recalibration using test labels."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import joblib
import numpy as np
from pathlib import Path
from eegcontrol.eeg import load_trials,training_arrays
from eegcontrol.research import save,policy_metrics
out=Path('outputs/research'); results=[]
for s in (2,3,4,5):
    artifact=joblib.load(out/f'S{s:03d}_logcov.joblib')
    ts=[t for t in load_trials(subject=s) if t.run in (12,14)]
    rng=np.random.default_rng(700+s)
    gain=np.exp(rng.normal(0,.25,(15,1)))
    for t in ts:
        t.eeg=t.eeg*gain+rng.normal(size=t.eeg.shape)*t.eeg.std(axis=-1,keepdims=True)*.25
    X,_=training_arrays(ts); y=np.array([t.label for t in ts])
    p=artifact['model'].predict_proba(X).reshape(len(y),4,4).mean(axis=1)
    cp=artifact['calibrator']; sets=cp.predict(p)
    results.append(dict(subject=s,set_coverage=float(sets[np.arange(len(y)),y].mean()),
        argmax=policy_metrics(p.argmax(axis=1),y),conformal=policy_metrics(cp.actions(p),y)))
save(out/'sensor_drift.json',dict(perturbation='Synthetic lognormal channel gain sigma .25 + white noise .25 channel std',subjects=results))
print(results)
