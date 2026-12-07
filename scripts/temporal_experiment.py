"""Develop, freeze, confirm and physically evaluate temporal EEG decisions.

Run from EEGcontrol with PYTHONPATH=src and single-thread numerical libraries.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from eegcontrol.research import save, policy_metrics
from eegcontrol.temporal import decide

OUT = Path('outputs/temporal')
KINDS = ('fixed', 'legacy', 'temporal')


def score(records, config):
    decisions = [decide(r['window_probabilities'], **config) for r in records]
    actions = [a for a, _ in decisions]
    metrics = policy_metrics(actions, [r['true_label'] for r in records])
    metrics['mean_decision_or_timeout_s'] = float(np.mean([t for _, t in decisions]))
    accepted_times = [t for a,t in decisions if a >= 0]
    metrics['mean_accepted_decision_s'] = float(np.mean(accepted_times)) if accepted_times else None
    metrics['timeouts'] = sum(a < 0 for a in actions)
    return metrics, decisions


def develop():
    if (OUT/'frozen_protocol.json').exists():
        raise RuntimeError('Protocol already frozen; do not overwrite after confirmation')
    records = []
    for s in (2,3,4,5):
        records += json.loads(Path(f'outputs/research/S{s:03d}_logcov_trials.json').read_text())
    # Development target: no more than 30% erroneous actions / all trials.
    # This is an empirical tuning constraint, NOT a future safety guarantee.
    selected = {}
    grid = []
    for kind in KINDS:
        candidates = []
        for threshold in np.arange(.25, 1.001, .025):
            for margin in ((0., .05, .1, .15, .2) if kind == 'temporal' else (0.,)):
                config = dict(kind=kind, threshold=round(float(threshold),3), margin=margin, confirmations=2)
                metrics,_ = score(records, config)
                row = dict(config=config, metrics=metrics)
                grid.append(row)
                if metrics['wrong_per_trial'] <= .30:
                    candidates.append(row)
        winner = max(candidates, key=lambda r:(r['metrics']['correct'],
            -r['metrics']['mean_decision_or_timeout_s'], -r['metrics']['wrong'], r['config']['threshold']))
        selected[kind+'_tuned'] = winner['config']
    policies = dict(argmax=dict(kind='argmax'), fixed_065=dict(kind='fixed',threshold=.65),
                    legacy_065=dict(kind='legacy',threshold=.65))
    policies.update(selected)
    protocol = dict(development_subjects=[2,3,4,5], confirmation_subjects=[6,7,8,9],
        decoder='logcov', train_runs=[4,6], reserved_unused_runs=[8,10], test_runs=[12,14],
        per_subject_training=True, risk_target_development=.30,
        selection='Max correct under risk cap; ties: lower mean decision-or-timeout, fewer wrong, higher threshold.',
        primary='temporal_tuned vs fixed_tuned; also compare legacy_tuned and original .65 gates',
        success='Look for more correct tasks without more wrong actions; otherwise report tradeoff or failure.',
        data_limit='Four-class cued replay; no online user feedback, no continuous idle-state detection.',
        policies=policies, code_sha256=hashlib.sha256(Path('src/eegcontrol/temporal.py').read_bytes()).hexdigest())
    save(OUT/'development_grid.json',grid)
    save(OUT/'development_summary.json',{k:score(records,c)[0] for k,c in policies.items()})
    save(OUT/'frozen_protocol.json',protocol)
    print(json.dumps(protocol,indent=2),flush=True)
    print(json.dumps(json.loads((OUT/'development_summary.json').read_text()),indent=2),flush=True)


def confirm():
    import joblib
    from eegcontrol.eeg import load_trials, training_arrays
    from eegcontrol.decoders import research_decoder
    protocol=json.loads((OUT/'frozen_protocol.json').read_text())
    assert protocol['code_sha256']==hashlib.sha256(Path('src/eegcontrol/temporal.py').read_bytes()).hexdigest()
    if (OUT/'confirmation_trials.json').exists():
        raise RuntimeError('Confirmation already exists; do not silently overwrite')
    records=[]
    for s in protocol['confirmation_subjects']:
        trials=load_trials(subject=s)
        train=[t for t in trials if t.run in protocol['train_runs']]
        test=[t for t in trials if t.run in protocol['test_runs']]
        X,y=training_arrays(train)
        model=research_decoder('logcov').fit(X,y)
        Xt,_=training_arrays(test)
        probs=model.predict_proba(Xt).reshape(len(test),4,4)
        joblib.dump(model,OUT/f'S{s:03d}_logcov.joblib')
        for t,p in zip(test,probs):
            records.append(dict(subject=s,run=t.run,index=t.index,true_label=t.label,window_probabilities=p.tolist()))
        print('Predicted subject',s,'train/test',len(train),len(test),flush=True)
    summaries={}
    for name,config in protocol['policies'].items():
        metrics,decisions=score(records,config)
        summaries[name]=metrics
        for r,(a,t) in zip(records,decisions):
            r.setdefault('actions',{})[name]=dict(action=a,time_s=t)
    per_subject={str(s):{k:score([r for r in records if r['subject']==s],c)[0]
        for k,c in protocol['policies'].items()} for s in protocol['confirmation_subjects']}
    # Paired resampling at subject level, not overlapping-window level.
    rng=np.random.default_rng(20261206)
    contrasts={}
    for base in ('fixed_tuned','legacy_tuned','fixed_065'):
        contrasts[base]={}
        for key in ('correct_per_trial','wrong_per_trial','mean_decision_or_timeout_s'):
            diff=np.array([per_subject[str(s)]['temporal_tuned'][key]-per_subject[str(s)][base][key]
                for s in protocol['confirmation_subjects']])
            boot=diff[rng.integers(0,len(diff),(10000,len(diff)))].mean(axis=1)
            contrasts[base][key]=dict(difference=float(diff.mean()),
                descriptive_subject_bootstrap_95=np.quantile(boot,[.025,.975]).tolist())
    save(OUT/'confirmation_trials.json',records)
    save(OUT/'confirmation_summary.json',dict(overall=summaries,per_subject=per_subject,
        paired_contrasts=contrasts,interval_caution='Only four subjects; exploratory uncertainty, not a general guarantee.'))
    print(json.dumps(summaries,indent=2),flush=True)


def physics():
    from eegcontrol.robot import PandaWorld
    from eegcontrol.eeg import COMMANDS
    records=json.loads((OUT/'confirmation_trials.json').read_text())
    path=OUT/'physics_trials.json'
    rows=json.loads(path.read_text()) if path.exists() else []
    for i,r in enumerate(records):
        if i < len(rows):
            assert (rows[i]['subject'],rows[i]['run'],rows[i]['index'])==(r['subject'],r['run'],r['index'])
            continue
        seed=20000+r['subject']*100+i
        measured={}
        for action in sorted({v['action'] for v in r['actions'].values()}-{-1}):
            with PandaWorld(seed=seed,perception='rgbd') as world:
                measured[action]=world.execute(COMMANDS[action])
        results={}
        for name,v in r['actions'].items():
            action=v['action']; robot=measured.get(action)
            results[name]=dict(action=action,robot=robot,
                intent_success=bool(robot and robot['success'] and action==r['true_label']))
        rows.append(dict(subject=r['subject'],run=r['run'],index=r['index'],true_label=r['true_label'],seed=seed,policies=results))
        save(path,rows)
        if i%10==0: print('Physics',i+1,'/',len(records),flush=True)
    summary={}
    for key in records[0]['actions']:
        rs=[r['policies'][key] for r in rows]
        picks=[v for v in rs if v['robot'] and v['robot']['kind']=='pick_place']
        intended=[r['policies'][key] for r in rows if r['true_label']<3]
        summary[key]=dict(n=len(rows),correct_tasks=sum(v['intent_success'] for v in rs),
            correct_target_picks=sum(v['intent_success'] for v in intended),intended_picks=len(intended),
            executed_picks=len(picks),physical_pick_successes=sum(v['robot']['success'] for v in picks))
    save(OUT/'physics_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['develop','confirm','physics'])
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    globals()[args.phase]()
