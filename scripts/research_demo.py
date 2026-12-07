"""First accepted pick and first abstention by protocol order, never by correctness."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from eegcontrol.eeg import load_trials,COMMANDS,LABELS
from eegcontrol.robot import PandaWorld
from eegcontrol.research import save
out=Path('outputs/research/demo'); out.mkdir(parents=True,exist_ok=True)
records=[]
for s in (2,3,4,5): records+=json.loads(Path(f'outputs/research/S{s:03d}_logcov_trials.json').read_text())
accepted=next(r for r in records if 0<=r['actions']['conformal_0.2']<3)
rejected=next(r for r in records if r['actions']['conformal_0.2']==-1)
reports=[]
for kind,r in [('first_accepted_pick',accepted),('first_abstention',rejected)]:
    ts=load_trials(subject=r['subject']); t=next(t for t in ts if t.run==r['run'] and t.index==r['index'])
    a=r['actions']['conformal_0.2']; members=[LABELS[i] for i,v in enumerate(r['sets']['conformal_0.2']) if v]
    command=COMMANDS[a] if a>=0 else 'ABSTAIN'
    context=dict(subject=r['subject'],signal=t.eeg[5].tolist(),probabilities=r['probabilities'],command=command,
                 gate_description=f'Conformal set size: {len(members)}')
    caption=f'S{r["subject"]:03d} R{r["run"]:02d} trial {r["index"]} | logcov + conformal | RGB-D | {command}'
    # Same seed as full physics evaluator for this chronological trial.
    per_subject=[x for x in records if x['subject']==r['subject']]
    trial_i=next(i for i,x in enumerate(per_subject) if x['run']==r['run'] and x['index']==r['index'])
    with PandaWorld(seed=10000+r['subject']*100+trial_i,perception='rgbd',video=out/f'{kind}.mp4',caption=caption,eeg_context=context) as w:
        if a>=0:
            result=w.execute(command)
            camera=Image.fromarray(w.locator.last_rgb)
            v,u=np.where(w.locator.last_mask); d=ImageDraw.Draw(camera)
            d.rectangle((int(u.min()),int(v.min()),int(u.max()),int(v.max())),outline='yellow',width=2)
            d.text((15,15),'RGB-D input; color pixels used for localization',fill='black')
            camera.save(out/'camera_detection.png')
        else:
            w.stage='WAIT: ambiguous intent; no command issued'; w.step(480)
            result=dict(executed=False,reason='ambiguous_or_empty_intent_set')
        Image.fromarray(w.render()).save(out/f'{kind}.png')
    reports.append(dict(selection_rule=kind,subject=r['subject'],run=r['run'],index=r['index'],
        true_label=r['true_label'],members=members,command=command,result=result))
    save(out/'manifest.json',reports)
