"""18-user cross-day external validation, binary classes reported separately."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from eegcontrol.decoders import research_decoder
from eegcontrol.binary_calibration import calibrated,actions,choose
from eegcontrol.research import save

OUT=Path('outputs/openbmi_full')


def select(y,n):
    indices=[]
    for c in (0,1):
        ix=np.flatnonzero(y==c)
        if len(ix)<n:raise ValueError('Insufficient class trials')
        indices.extend(ix[:n])
    return np.sort(indices)


def metrics(a,y):
    a=np.asarray(a);y=np.asarray(y);accepted=a>=0
    return dict(n=len(y),correct=int((accepted&(a==y)).sum()),wrong=int((accepted&(a!=y)).sum()),
        abstain=int((~accepted).sum()),correct_rate=float((accepted&(a==y)).mean()),wrong_rate=float((accepted&(a!=y)).mean()))


def prepare(s):
    path=OUT/f'S{s:03d}_inputs.json'
    if path.exists():return json.loads(path.read_text())
    with np.load(f'data/openbmi_full/cache/S{s:03d}_day1.npz') as a,np.load(f'data/openbmi_full/cache/S{s:03d}_day2.npz') as b:
        X=np.concatenate([a['train_X'],a['test_X']]).astype(float)
        y=np.concatenate([a['train_y'],a['test_y']])
        Xc=b['train_X'].astype(float);yc=b['train_y']
        Xt=b['test_X'].astype(float);yt=b['test_y']
    ti=np.arange(len(y));ci=np.arange(len(yc))
    if (len(y),len(yc),len(yt))!=(200,100,100):raise ValueError('Unexpected trial count; no silent subsampling')
    model=research_decoder('logcov').fit(X.reshape(-1,*X.shape[2:]),np.repeat(y,4))
    pc=model.predict_proba(Xc.reshape(-1,*Xc.shape[2:])).reshape(len(yc),4,2).mean(axis=1)
    pt=model.predict_proba(Xt.reshape(-1,*Xt.shape[2:])).reshape(len(yt),4,2).mean(axis=1)
    joblib.dump(model,OUT/f'S{s:03d}_base.joblib')
    combined=np.concatenate([X,Xc]);combined_y=np.concatenate([y,yc])
    full=research_decoder('logcov').fit(combined.reshape(-1,*combined.shape[2:]),np.repeat(combined_y,4))
    pf=full.predict_proba(Xt.reshape(-1,*Xt.shape[2:])).reshape(len(yt),4,2).mean(axis=1)
    recent=research_decoder('logcov').fit(Xc.reshape(-1,*Xc.shape[2:]),np.repeat(yc,4))
    pr=recent.predict_proba(Xt.reshape(-1,*Xt.shape[2:])).reshape(len(yt),4,2).mean(axis=1)
    # Joint arm has exactly the same 300 user labels: 250 training + 50 calibration.
    ji=select(yc,25);jc=np.array([i for i in range(len(yc)) if i not in set(ji)])
    joint_X=np.concatenate([X,Xc[ji]]);joint_y=np.concatenate([y,yc[ji]])
    joint=research_decoder('logcov').fit(joint_X.reshape(-1,*joint_X.shape[2:]),np.repeat(joint_y,4))
    jpc=joint.predict_proba(Xc[jc].reshape(-1,*Xc.shape[2:])).reshape(len(jc),4,2).mean(axis=1)
    jpt=joint.predict_proba(Xt.reshape(-1,*Xt.shape[2:])).reshape(len(yt),4,2).mean(axis=1)
    joblib.dump(full,OUT/f'S{s:03d}_train300.joblib')
    joblib.dump(joint,OUT/f'S{s:03d}_train250.joblib')
    data=dict(subject=s,pc=pc.tolist(),yc=yc.tolist(),pt=pt.tolist(),yt=yt.tolist(),full=pf.tolist(),recent=pr.tolist(),
        training_indices=ti.tolist(),calibration_indices=ci.tolist(),class_mapping={'0':'right/red','1':'left/blue'},
        joint_pc=jpc.tolist(),joint_yc=yc[jc].tolist(),joint_pt=jpt.tolist(),
        joint_train_day2_indices=ji.tolist(),joint_calibration_indices=jc.tolist())
    save(path,data);print('Prepared external user',s,flush=True);return data


def freeze():
    path=OUT/'initial_protocol.json'
    if path.exists():raise RuntimeError('External initial protocol already frozen')
    files=['src/eegcontrol/binary_calibration.py','scripts/openbmi_full_experiment.py','scripts/openbmi_full_data.py']
    save(path,dict(subjects=list(range(1,55)),development=list(range(1,37)),confirmation=list(range(37,55)),
        train='Day1 train AND test, all 200 trials',calibration='Day2 train, all 100 trials',test='Day2 test all 100 trials',
        joint='250 training (day1 all + first25/class day2 train), 50 calibration (remaining day2 train); same 300 labels total',
        day1_test_repurpose='Day1 file field named test is historical within-day feedback data, used as source training. Only Day2 test is held-out target evaluation.',
        thresholds='Binary .5:.025:1 plus 1.01; max correct at <=30% calibration wrong/all; ties fewer wrong then larger threshold',
        hyperparameters='Regularization .01/.1/1 on development users; choose maximum correct at <=30% wrong, otherwise minimum wrong; ties fewer wrong then larger regularization',
        decision_seconds=4.,primary='bias_personal vs raw_personal; all baselines reported',
        code_sha256={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}))


def develop():
    path=OUT/'frozen_protocol.json'
    if path.exists():raise RuntimeError('External parameters already frozen')
    protocol=json.loads((OUT/'initial_protocol.json').read_text())
    ds=[prepare(s) for s in protocol['development']];y=np.concatenate([d['yt'] for d in ds]);selected={};grid=[]
    for bias,name in [(False,'temperature'),(True,'bias'),(True,'joint')]:
        candidates=[]
        for reg in [.01,.1,1.]:
            aa=[]
            for d in ds:
                fields=('joint_pc','joint_yc','joint_pt') if name=='joint' else ('pc','yc','pt')
                q,t,_=calibrated(*(d[k] for k in fields),reg,bias);aa.extend(actions(q,t))
            row=dict(regularization=reg,**metrics(aa,y));candidates.append(row);grid.append(dict(method=name,**row))
        feasible=[r for r in candidates if r['wrong_rate']<=.30]
        winner=max(feasible,key=lambda r:(r['correct'],-r['wrong'],r['regularization'])) if feasible else min(candidates,key=lambda r:(r['wrong'],-r['correct'],-r['regularization']))
        selected[name]=winner['regularization']
    thresholds={k:choose(np.concatenate([d[k] for d in ds]),y) for k in ['pt','full','recent']}
    protocol.update(selected=selected,global_thresholds=thresholds)
    save(OUT/'development_grid.json',grid);save(path,protocol);print('Frozen external parameters',selected,thresholds,flush=True)


def confirm():
    if (OUT/'confirmation_trials.json').exists():raise RuntimeError('External confirmation already exists')
    p=json.loads((OUT/'frozen_protocol.json').read_text())
    for f,h in p['code_sha256'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
    rows=[];params={}
    for s in p['confirmation']:
        d=prepare(s);pt=np.array(d['pt']);yt=np.array(d['yt'])
        qt,tt,mt=calibrated(d['pc'],d['yc'],pt,p['selected']['temperature'],False)
        qb,tb,mb=calibrated(d['pc'],d['yc'],pt,p['selected']['bias'],True)
        qj,tj,mj=calibrated(d['joint_pc'],d['joint_yc'],d['joint_pt'],p['selected']['joint'],True)
        a=dict(raw_argmax=pt.argmax(axis=1),raw_fixed065=actions(pt,.65),raw_global=actions(pt,p['global_thresholds']['pt']),
            raw_personal=actions(pt,choose(d['pc'],d['yc'])),temperature_personal=actions(qt,tt),
            bias_argmax=qb.argmax(axis=1),bias_personal=actions(qb,tb),
            full_argmax=np.argmax(d['full'],axis=1),full_global=actions(d['full'],p['global_thresholds']['full']),
            recent_global=actions(d['recent'],p['global_thresholds']['recent']),
            joint_argmax=qj.argmax(axis=1),joint_personal=actions(qj,tj))
        params[str(s)]=dict(temperature=mt,bias=mb,joint=mj)
        for i,y in enumerate(yt):rows.append(dict(subject=s,index=i,true_label=int(y),probabilities=pt[i].tolist(),
            calibrated_probabilities=qb[i].tolist(),actions={k:int(v[i]) for k,v in a.items()}))
    names=list(rows[0]['actions']);overall={k:metrics([r['actions'][k] for r in rows],[r['true_label'] for r in rows]) for k in names}
    per={str(s):{k:metrics([r['actions'][k] for r in rows if r['subject']==s],[r['true_label'] for r in rows if r['subject']==s]) for k in names} for s in p['confirmation']}
    rng=np.random.default_rng(20261206);contrasts={}
    for base in ['raw_personal','raw_global','full_global','temperature_personal','joint_personal']:
        contrasts[base]={}
        for key in ['correct_rate','wrong_rate']:
            diff=np.array([v['bias_personal'][key]-v[base][key] for v in per.values()]);boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
            contrasts[base][key]=dict(difference=float(diff.mean()),subject_bootstrap95=np.quantile(boot,[.025,.975]).tolist())
    save(OUT/'personal_parameters.json',params);save(OUT/'confirmation_trials.json',rows)
    save(OUT/'confirmation_summary.json',dict(overall=overall,per_subject=per,paired_contrasts=contrasts,
        physical_outcomes_measured=False,note='Binary cross-day dataset; never compare accuracy directly with PhysioNet four-class results.'))
    print(json.dumps(overall,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['freeze','develop','confirm']);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);globals()[a.phase]()
