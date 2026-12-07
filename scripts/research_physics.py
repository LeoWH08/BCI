"""All confirmation trials: real RGB-D physics for argmax, reused for identical CP actions."""
import json
import os
import time
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
from eegcontrol.robot import PandaWorld
from eegcontrol.eeg import COMMANDS
from eegcontrol.research import save

out=Path('outputs/research'); rows=[]
policies=('argmax','threshold','conformal_0.2')
for subject in (2,3,4,5):
    path=out/f'S{subject:03d}_logcov_trials.json'
    deadline=time.monotonic()+2400
    while not path.exists():
        if time.monotonic()>deadline: raise TimeoutError(str(path))
        time.sleep(5)
    records=json.loads(path.read_text())
    for i,t in enumerate(records):
        seed=10000+subject*100+i
        physical={}
        # Each accepted CP singleton is the same argmax action. Still verify
        # that equivalence rather than assuming it in the evaluator.
        for action in sorted(set(t['actions'][k] for k in policies)-{-1}):
            with PandaWorld(seed=seed,perception='rgbd') as world:
                physical[action]=world.execute(COMMANDS[action])
        evaluations={}
        for key in policies:
            action=t['actions'][key]; robot=physical.get(action)
            evaluations[key]=dict(action=action,robot=robot,
                intent_success=bool(robot and robot['success'] and action==t['true_label']),
                wrong_intent=bool(action>=0 and action!=t['true_label']))
        rows.append(dict(subject=subject,run=t['run'],index=t['index'],seed=seed,
                         true_label=t['true_label'],policies=evaluations))
        save(out/'physics_trials.json',rows)
        print(subject,i,'CP',t['actions']['conformal_0.2'],'argmax',t['actions']['argmax'],flush=True)
summary={}
for policy in policies:
    r=[x['policies'][policy] for x in rows]
    picks=[v for v in r if v['robot'] and v['robot']['kind']=='pick_place']
    intended=[v['policies'][policy] for v in rows if v['true_label']<3]
    summary[policy]=dict(n=len(r),accepted=sum(v['action']>=0 for v in r),
        wrong_intents=sum(v['wrong_intent'] for v in r),
        intent_successes=sum(v['intent_success'] for v in r),
        intent_success_rate=sum(v['intent_success'] for v in r)/len(r),
        executed_picks=len(picks),physical_pick_successes=sum(v['robot']['success'] for v in picks),
        intended_picks=len(intended),correct_pick_successes=sum(v['intent_success'] for v in intended))
save(out/'physics_summary.json',dict(decoder='logcov',subjects=[2,3,4,5],policies=summary,
    cache='Same subject/trial/command executed once; identical commands share measured physics outcomes. No label-driven scene selection.'))
