"""Frozen multi-subject calibration/evaluation protocol. Outputs never overwrite v1."""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import accuracy_score,balanced_accuracy_score
from .eeg import load_trials,training_arrays,CommandGate,COMMANDS
from .decoders import research_decoder
from .uncertainty import IntentSet

def save(path,data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def policy_metrics(actions,y):
    a=np.array(actions); y=np.array(y); accepted=a>=0
    correct=accepted & (a==y); wrong=accepted & (a!=y)
    pick=y<3
    return dict(n=len(y),accepted=int(accepted.sum()),correct=int(correct.sum()),wrong=int(wrong.sum()),
        coverage=float(accepted.mean()),correct_per_trial=float(correct.mean()),wrong_per_trial=float(wrong.mean()),
        selective_error=float(wrong.sum()/accepted.sum()) if accepted.any() else None,
        intended_pick_trials=int(pick.sum()),correct_picks=int((correct&pick).sum()),
        correct_pick_per_intended=float(correct[pick].mean()) if pick.any() else None)

def evaluate_subject(subject,out):
    trials=load_trials(subject=subject)
    splits={k:[t for t in trials if t.run in runs] for k,runs in
            dict(train=(4,6),calibration=(8,10),test=(12,14)).items()}
    X,y=training_arrays(splits['train'])
    Xcal,_=training_arrays(splits['calibration']); yc=np.array([t.label for t in splits['calibration']])
    Xt,_=training_arrays(splits['test']); yt=np.array([t.label for t in splits['test']])
    result=dict(subject=subject,role='development' if subject==1 else 'confirmation',
                counts={k:len(v) for k,v in splits.items()},models={})
    for name in ['csp','logcov','fbcsp']:
        model=research_decoder(name); model.fit(X,y)
        pc=model.predict_proba(Xcal).reshape(len(yc),4,4).mean(axis=1)
        windows=model.predict_proba(Xt).reshape(len(yt),4,4); pt=windows.mean(axis=1)
        prediction=pt.argmax(axis=1)
        policies={'argmax':prediction, 'threshold':np.where(pt.max(axis=1)>=.65,prediction,-1)}
        if name=='csp':
            gated=[]; legacy_latencies=[]
            for sequence in windows:
                gate=CommandGate(.65); command=None
                latency=None
                for j,prob in enumerate(sequence):
                    value=gate.update(prob)
                    if value is not None:
                        command=value; latency=2.5+.5*j
                gated.append(COMMANDS.index(command) if command else -1)
                if latency is not None: legacy_latencies.append(latency)
            policies['legacy_gate']=np.array(gated)
        sets={}; calibration={}
        for alpha in (.1,.2,.3):
            cp=IntentSet(alpha).fit(pc,yc); predicted_set=cp.predict(pt)
            key=f'conformal_{alpha}'
            policies[key]=cp.actions(pt); sets[key]=predicted_set.tolist()
            calibration[key]=dict(n=cp.n_,rank=cp.rank_,q=cp.q_ if np.isfinite(cp.q_) else None,
                empirical_set_coverage=float(predicted_set[np.arange(len(yt)),yt].mean()),
                mean_set_size=float(predicted_set.sum(axis=1).mean()))
            if alpha==.2:
                joblib.dump(dict(model=model,calibrator=cp,subject=subject),out/f'S{subject:03d}_{name}.joblib')
        result['models'][name]=dict(accuracy=float(accuracy_score(yt,prediction)),
            balanced_accuracy=float(balanced_accuracy_score(yt,prediction)),
            brier=float(np.mean(np.sum((pt-np.eye(4)[yt])**2,axis=1))),
            calibration=calibration,policies={k:policy_metrics(a,yt) for k,a in policies.items()})
        for key,metrics in result['models'][name]['policies'].items():
            metrics['mean_accepted_decision_s']=(float(np.mean(legacy_latencies)) if legacy_latencies else None) if key=='legacy_gate' else (4.0 if metrics['accepted'] else None)
        records=[dict(subject=subject,run=t.run,index=t.index,true_label=int(t.label),
                      probabilities=pt[i].tolist(),window_probabilities=windows[i].tolist(),
                      actions={k:int(a[i]) for k,a in policies.items()},
                      sets={k:a[i] for k,a in sets.items()}) for i,t in enumerate(splits['test'])]
        save(out/f'S{subject:03d}_{name}_trials.json',records)
        print(subject,name,'acc',result['models'][name]['accuracy'],
              'CP',result['models'][name]['policies']['conformal_0.2'],flush=True)
    save(out/f'S{subject:03d}_metrics.json',result)
    return result

def aggregate(out,subjects):
    rows=[json.loads((out/f'S{s:03d}_metrics.json').read_text()) for s in subjects if s!=1]
    agg={}
    if not rows: return
    for name in ('csp','logcov','fbcsp'):
        policies={}
        for key in rows[0]['models'][name]['policies']:
            trials=[]
            for r in rows:
                trials+=json.loads((out/f'S{r["subject"]:03d}_{name}_trials.json').read_text())
            policies[key]=policy_metrics([r['actions'][key] for r in trials],[r['true_label'] for r in trials])
        agg[name]=dict(mean_subject_accuracy=float(np.mean([r['models'][name]['accuracy'] for r in rows])),
                      policies=policies,mean_subject_set_coverage=float(np.mean([
                          r['models'][name]['calibration']['conformal_0.2']['empirical_set_coverage'] for r in rows])))
    save(out/'cohort_summary.json',dict(subjects=[r['subject'] for r in rows],models=agg))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for name,model in agg.items():
        vals=[model['policies'][k] for k in ('argmax','threshold','conformal_0.3','conformal_0.2','conformal_0.1')]
        axs[0].plot([v['coverage'] for v in vals],[v['selective_error'] for v in vals],'o-',label=name)
    axs[0].set(xlabel='Action coverage',ylabel='Wrong / accepted',title='Frozen S002-S005 cohort',xlim=(0,1.05),ylim=(0,1))
    axs[0].legend()
    names=['csp','logcov','fbcsp']; x=np.arange(len(names))
    for delta,key in [(-.18,'argmax'),(.18,'conformal_0.2')]:
        axs[1].bar(x+delta,[agg[n]['policies'][key]['correct_per_trial'] for n in names],width=.36,label=key)
    axs[1].set(xticks=x,xticklabels=names,ylabel='Correct / all trials',ylim=(0,1),title='Abstention cost must be reported')
    axs[1].legend(); fig.tight_layout(); fig.savefig(out/'risk_coverage.png',dpi=180); plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--subjects',nargs='+',type=int,default=[2,3,4,5]); p.add_argument('--output',default='outputs/research')
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    for s in a.subjects: evaluate_subject(s,out)
    aggregate(out,a.subjects)
