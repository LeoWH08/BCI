"""Exploratory, post-primary-result budget ablation. Not a fresh test claim."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np
from eegcontrol.eeg import load_trials,training_arrays
from eegcontrol.decoders import research_decoder
from eegcontrol.uncertainty import IntentSet
from eegcontrol.research import save,policy_metrics
out=Path('outputs/research'); rows=[]
for subject in (2,3,4,5):
    ts=load_trials(subject=subject)
    test=[t for t in ts if t.run in (12,14)]; Xt,_=training_arrays(test); yt=np.array([t.label for t in test])
    for per_run in (0,5,10,15):
        calibration=[]
        for run in (8,10):
            group=[t for t in ts if t.run==run]
            if per_run: calibration.extend(group[-per_run:])
        calkeys={(t.run,t.index) for t in calibration}
        train=[t for t in ts if t.run in (4,6,8,10) and (t.run,t.index) not in calkeys]
        X,y=training_arrays(train)
        for name in ('csp','logcov'):
            model=research_decoder(name); model.fit(X,y)
            p=model.predict_proba(Xt).reshape(len(test),4,4).mean(axis=1)
            row=dict(subject=subject,model=name,train_n=len(train),calibration_n=len(calibration),
                     argmax=policy_metrics(p.argmax(axis=1),yt))
            if calibration:
                Xc,_=training_arrays(calibration); yc=np.array([t.label for t in calibration])
                pc=model.predict_proba(Xc).reshape(len(calibration),4,4).mean(axis=1)
                cp=IntentSet(.2).fit(pc,yc); sets=cp.predict(p)
                row['conformal']=policy_metrics(cp.actions(p),yt)
                row['set_coverage']=float(sets[np.arange(len(test)),yt].mean())
            rows.append(row); print(subject,name,len(train),row['argmax']['correct_per_trial'],flush=True)
            save(out/'calibration_budget.json',dict(status='Exploratory; designed after primary cohort results; same test cohort reused',rows=rows))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(11,4))
for name in ('csp','logcov'):
    keys=(0,10,20,30)
    accuracy=[np.mean([r['argmax']['correct_per_trial'] for r in rows if r['model']==name and r['calibration_n']==k]) for k in keys]
    axs[0].plot(keys,accuracy,'o-',label=name)
    coverage=[np.mean([r['conformal']['coverage'] for r in rows if r['model']==name and r['calibration_n']==k]) for k in keys[1:]]
    axs[1].plot(keys[1:],coverage,'o-',label=name)
axs[0].set(xlabel='Calibration trials out of fixed budget 60',ylabel='Test classification accuracy',ylim=(0,1))
axs[1].set(xlabel='Calibration trials out of fixed budget 60',ylabel='Singleton action coverage',ylim=(0,1))
for ax in axs: ax.legend(); ax.grid(alpha=.2)
fig.suptitle('Exploratory budget ablation: same test cohort reused')
fig.tight_layout(); fig.savefig(out/'calibration_budget.png',dpi=180)
