"""Frozen individualized EEG calibration experiment, CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from eegcontrol.eeg import load_trials,training_arrays
from eegcontrol.decoders import research_decoder
from eegcontrol.personalization import crossfit,choose_threshold,actions
from eegcontrol.research import save,policy_metrics

OUT=Path('outputs/personalization')
DEVELOPMENT=[6,7,8,9]
CONFIRMATION=[10,11,12,13]
REGULARIZATIONS=[.01,.1,1.]


def hashes():
    return {p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
        ['src/eegcontrol/personalization.py','scripts/personalization_experiment.py']}


def prepare(subject):
    path=OUT/f'S{subject:03d}_inputs.json'
    if path.exists(): return json.loads(path.read_text())
    trials=load_trials(subject=subject)
    splits={k:[t for t in trials if t.run in runs] for k,runs in
        dict(train=[4,6],calibration=[8,10],test=[12,14]).items()}
    X,y=training_arrays(splits['train'])
    model=research_decoder('logcov').fit(X,y)
    data=dict(subject=subject,counts={k:len(v) for k,v in splits.items()})
    for key in ['calibration','test']:
        ts=splits[key];a,_=training_arrays(ts)
        p=model.predict_proba(a).reshape(len(ts),4,4).mean(axis=1)
        data[key]=[dict(subject=subject,run=t.run,index=t.index,true_label=t.label,probabilities=q.tolist()) for t,q in zip(ts,p)]
    X60,y60=training_arrays(splits['train']+splits['calibration'])
    model60=research_decoder('logcov').fit(X60,y60)
    Xt,_=training_arrays(splits['test'])
    p60=model60.predict_proba(Xt).reshape(len(splits['test']),4,4).mean(axis=1)
    data['test_train60']=p60.tolist()
    joblib.dump(model,OUT/f'S{subject:03d}_train30.joblib')
    joblib.dump(model60,OUT/f'S{subject:03d}_train60.joblib')
    save(path,data)
    print('Prepared',subject,data['counts'],flush=True)
    return data


def arrays(data,key):
    return np.array([r['probabilities'] for r in data[key]]),np.array([r['true_label'] for r in data[key]])


def calibrated(data,regularization,bias):
    pc,yc=arrays(data,'calibration');pt,yt=arrays(data,'test')
    model,oof,folds=crossfit(pc,yc,regularization,bias)
    threshold=choose_threshold(oof,yc)
    q=model.predict_proba(pt)
    return q,threshold,dict(regularization=regularization,temperature=model.temperature_,
        bias=model.bias_.tolist(),threshold=threshold,folds=folds,oof_probabilities=oof.tolist())


def prob_metrics(p,y):
    return dict(accuracy=float((p.argmax(axis=1)==y).mean()),
        nll=float(-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()),
        brier=float(np.mean(np.sum((p-np.eye(4)[y])**2,axis=1))))


def develop():
    if (OUT/'frozen_protocol.json').exists(): raise RuntimeError('Protocol already frozen')
    ds=[prepare(s) for s in DEVELOPMENT]
    y=np.concatenate([arrays(d,'test')[1] for d in ds])
    raw=np.concatenate([arrays(d,'test')[0] for d in ds])
    full=np.concatenate([d['test_train60'] for d in ds])
    selected={};grid=[]
    for bias,name in [(False,'temperature'),(True,'bias')]:
        candidates=[]
        for reg in REGULARIZATIONS:
            aa=[];qq=[]
            for d in ds:
                q,threshold,_=calibrated(d,reg,bias)
                aa.extend(actions(q,threshold));qq.extend(q)
            metrics=policy_metrics(aa,y)
            row=dict(name=name,regularization=reg,metrics=metrics,probability_metrics=prob_metrics(np.array(qq),y))
            candidates.append(row);grid.append(row)
        feasible=[r for r in candidates if r['metrics']['wrong_per_trial']<=.30]
        if feasible:
            winner=max(feasible,key=lambda r:(r['metrics']['correct'],-r['metrics']['wrong'],r['regularization']))
        else:
            winner=min(candidates,key=lambda r:(r['metrics']['wrong'],-r['metrics']['correct'],-r['regularization']))
        selected[name]=winner['regularization']
    protocol=dict(development_subjects=DEVELOPMENT,confirmation_subjects=CONFIRMATION,
        train_runs=[4,6],calibration_runs=[8,10],test_runs=[12,14],decoder='logcov',
        decision_s=4.,risk_budget=.30,regularization_grid=REGULARIZATIONS,selected=selected,
        raw_global_threshold=choose_threshold(raw,y),train60_global_threshold=choose_threshold(full,y),
        personal_threshold_selection='Max correct subject-calibration trials under <=30% wrong/all; tie fewer wrong then higher threshold. Grid .25: .025:1 plus 1.01 abstain.',
        regularization_selection='Development max correct under <=30% wrong/all; tie fewer wrong then larger regularization. If none feasible, minimum wrong then maximum correct then larger regularization.',
        calibration_split='5-fold stratified trial-level OOF for calibrated thresholds, full 30-trial fit for inference. Raw personal threshold uses same 30 calibration labels.',
        primary='bias_personal versus raw_personal (same 30+30 budget); compare temperature_personal and train60_fixed equal-total-data control.',
        success='More correct tasks without more wrong, or fewer wrong without fewer correct. Otherwise report tradeoff/failure.',
        safety='Empirical calibration budget is not a guaranteed test risk bound.',code_sha256=hashes())
    save(OUT/'development_grid.json',grid)
    save(OUT/'frozen_protocol.json',protocol)
    print(json.dumps(protocol,indent=2),flush=True)


def confirm():
    protocol=json.loads((OUT/'frozen_protocol.json').read_text())
    assert hashes()==protocol['code_sha256']
    if (OUT/'confirmation_trials.json').exists(): raise RuntimeError('Confirmation already exists')
    rows=[];parameters={};probability_rows={k:[] for k in ['raw','temperature','bias','train60']}
    for subject in protocol['confirmation_subjects']:
        d=prepare(subject);pc,yc=arrays(d,'calibration');pt,y=arrays(d,'test')
        qt,tt,mt=calibrated(d,protocol['selected']['temperature'],False)
        qb,tb,mb=calibrated(d,protocol['selected']['bias'],True)
        personal=choose_threshold(pc,yc)
        p60=np.array(d['test_train60'])
        policies=dict(raw_argmax=pt.argmax(axis=1),raw_fixed065=actions(pt,.65),
            raw_fixed_tuned=actions(pt,protocol['raw_global_threshold']),raw_personal=actions(pt,personal),
            temperature_personal=actions(qt,tt),bias_argmax=qb.argmax(axis=1),bias_personal=actions(qb,tb),
            train60_argmax=p60.argmax(axis=1),train60_fixed=actions(p60,protocol['train60_global_threshold']))
        parameters[str(subject)]=dict(raw_threshold=personal,temperature=mt,bias=mb)
        for k,p in [('raw',pt),('temperature',qt),('bias',qb),('train60',p60)]:
            probability_rows[k].extend(p.tolist())
        for i,r in enumerate(d['test']):
            rows.append(dict(**r,calibrated_probabilities=qb[i].tolist(),
                temperature_probabilities=qt[i].tolist(),train60_probabilities=p60[i].tolist(),
                actions={k:int(a[i]) for k,a in policies.items()}))
    names=list(rows[0]['actions']);y=np.array([r['true_label'] for r in rows])
    overall={k:policy_metrics([r['actions'][k] for r in rows],y) for k in names}
    per_subject={str(s):{k:policy_metrics([r['actions'][k] for r in rows if r['subject']==s],
        [r['true_label'] for r in rows if r['subject']==s]) for k in names} for s in protocol['confirmation_subjects']}
    rng=np.random.default_rng(20261206);contrasts={}
    for base in ['raw_personal','raw_fixed065','train60_fixed','temperature_personal']:
        contrasts[base]={}
        for key in ['correct_per_trial','wrong_per_trial']:
            diff=np.array([m['bias_personal'][key]-m[base][key] for m in per_subject.values()])
            boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
            contrasts[base][key]=dict(difference=float(diff.mean()),descriptive_subject_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    save(OUT/'personal_parameters.json',parameters)
    save(OUT/'confirmation_trials.json',rows)
    save(OUT/'confirmation_summary.json',dict(overall=overall,per_subject=per_subject,
        probability_metrics={k:prob_metrics(np.array(p),y) for k,p in probability_rows.items()},
        paired_contrasts=contrasts,decision_s=4.,note='Only four new subjects. All thresholds selected without their test labels.'))
    print(json.dumps(overall,indent=2),flush=True)


def physics():
    from eegcontrol.robot import PandaWorld
    from eegcontrol.eeg import COMMANDS
    records=json.loads((OUT/'confirmation_trials.json').read_text())
    path=OUT/'physics_trials.json';rows=json.loads(path.read_text()) if path.exists() else []
    for i,r in enumerate(records):
        if i<len(rows):
            assert (r['subject'],r['run'],r['index'])==(rows[i]['subject'],rows[i]['run'],rows[i]['index'])
            continue
        seed=30000+r['subject']*100+i;measured={}
        for action in sorted(set(r['actions'].values())-{-1}):
            with PandaWorld(seed=seed,perception='rgbd') as world: measured[action]=world.execute(COMMANDS[action])
        results={k:dict(action=a,robot=measured.get(a),
            intent_success=bool(a>=0 and a==r['true_label'] and measured[a]['success'])) for k,a in r['actions'].items()}
        rows.append(dict(subject=r['subject'],run=r['run'],index=r['index'],true_label=r['true_label'],seed=seed,policies=results))
        save(path,rows)
        if i%10==0: print('Physics',i+1,'/',len(records),flush=True)
    summary={}
    for key in records[0]['actions']:
        rr=[r['policies'][key] for r in rows];picks=[v for v in rr if v['robot'] and v['robot']['kind']=='pick_place']
        intended=[r['policies'][key] for r in rows if r['true_label']<3]
        summary[key]=dict(n=len(rows),correct_tasks=sum(v['intent_success'] for v in rr),
            intended_picks=len(intended),correct_target_picks=sum(v['intent_success'] for v in intended),
            executed_picks=len(picks),physical_pick_successes=sum(v['robot']['success'] for v in picks))
    save(OUT/'physics_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['develop','confirm','physics'])
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True);globals()[args.phase]()
