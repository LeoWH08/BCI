"""Replay a saved user's calibrated model into the robot; first accepted pick.

Selection is chronological and never uses true labels. The EEG panel in the
robot video summarizes the preceding replay, not live concurrent acquisition.
"""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from eegcontrol.eeg import ReplayDecoder,load_trials,COMMANDS
from eegcontrol.personalization import PersonalCalibrator,actions
from eegcontrol.robot import PandaWorld
from eegcontrol.research import save

parser=argparse.ArgumentParser();parser.add_argument('--subject',type=int,default=10)
args=parser.parse_args();out=Path('outputs/personalization');demo=out/'demo';demo.mkdir(exist_ok=True)
model=joblib.load(out/f'S{args.subject:03d}_train30.joblib')
params=json.loads((out/'personal_parameters.json').read_text())[str(args.subject)]['bias']
calibrator=PersonalCalibrator();calibrator.temperature_=params['temperature'];calibrator.bias_=np.array(params['bias'])
records=json.loads((out/'confirmation_trials.json').read_text())
for trial in load_trials(subject=args.subject):
    if trial.run not in (12,14): continue
    replay=ReplayDecoder(model);windows=[]
    for i in range(0,trial.eeg.shape[1],16):
        for sec,p in replay.push(trial.eeg[:,i:i+16]): windows.append(p)
    q=calibrator.predict_proba(np.mean(windows,axis=0)[None,:])[0]
    action=int(actions(q[None,:],params['threshold'])[0])
    if not 0<=action<3: continue
    row_i=next(i for i,r in enumerate(records) if (r['subject'],r['run'],r['index'])==(args.subject,trial.run,trial.index))
    assert records[row_i]['actions']['bias_personal']==action
    context=dict(subject=args.subject,signal=trial.eeg[5].tolist(),probabilities=q.tolist(),
        command=COMMANDS[action],gate_description=f'Personal calibration; threshold {params["threshold"]:.3f}')
    video=demo/f'S{args.subject:03d}_first_accepted_pick.mp4'
    caption=f'S{args.subject:03d} R{trial.run:02d} trial {trial.index} | Personalized EEG replay | {COMMANDS[action]}'
    with PandaWorld(seed=30000+args.subject*100+row_i,perception='rgbd',video=video,caption=caption,eeg_context=context) as world:
        result=world.execute(COMMANDS[action])
    save(demo/f'S{args.subject:03d}_manifest.json',dict(selection='First accepted pick in chronological order, no label-based filtering',
        subject=args.subject,run=trial.run,index=trial.index,command=COMMANDS[action],true_label=trial.label,
        intent_success=bool(action==trial.label and result['success']),robot=result,video=str(video),
        caveat='EEG is replayed before robot execution; video panel is a static summary, not concurrent live EEG.'))
    print('Saved',video,'correct intent:',action==trial.label,flush=True)
    break
else:
    print('No accepted pick for this user; no video generated.',flush=True)
