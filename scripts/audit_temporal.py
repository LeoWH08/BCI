"""Check data integrity and actual incremental replay against frozen evaluation."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from eegcontrol.eeg import load_trials, ReplayDecoder
from eegcontrol.temporal import decide
from eegcontrol.research import save

out=Path('outputs/temporal')
protocol=json.loads((out/'frozen_protocol.json').read_text())
assert hashlib.sha256(Path('src/eegcontrol/temporal.py').read_bytes()).hexdigest()==protocol['code_sha256']
records=json.loads((out/'confirmation_trials.json').read_text())
checks=[]; files=[]
for s in protocol['confirmation_subjects']:
    manifest=json.loads(Path(f'data/S{s:03d}_manifest.json').read_text())
    for entry in manifest:
        p=Path('data')/entry['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256']
        files.append(entry['file'])
    model=joblib.load(out/f'S{s:03d}_logcov.joblib')
    trials={(t.run,t.index):t for t in load_trials(subject=s)}
    for r in [r for r in records if r['subject']==s]:
        assert r['run'] in protocol['test_runs']
        trial=trials[r['run'],r['index']]
        replay=ReplayDecoder(model)
        consumed=[]
        def probabilities():
            for i in range(0,trial.eeg.shape[1],16):
                for sec,p in replay.push(trial.eeg[:,i:i+16]):
                    j=len(consumed)
                    assert np.allclose(p,r['window_probabilities'][j],rtol=1e-7,atol=1e-8)
                    consumed.append(sec)
                    yield p
        action,time=decide(probabilities(),**protocol['policies']['temporal_tuned'])
        expected=r['actions']['temporal_tuned']
        assert (action,time)==(expected['action'],expected['time_s'])
        assert replay.buffer.shape[1]/160==time
        checks.append(dict(subject=s,run=r['run'],index=r['index'],action=action,
            consumed_signal_s=replay.buffer.shape[1]/160,windows_consumed=len(consumed)))
save(out/'causal_replay_audit.json',dict(verified_edfs=len(files),verified_trials=len(checks),
    description='Actual 0.1s chunk ReplayDecoder predictions match offline probabilities; signal feed stops at accepted decision.',
    code_sha256=protocol['code_sha256'],files=files,trials=checks))
print('Verified EDFs:',len(files),'causal replay trials:',len(checks))

physical_path=out/'physics_summary.json'
if physical_path.exists():
    rows=json.loads((out/'physics_trials.json').read_text())
    assert len(rows)==len(records)==120
    for r,p in zip(records,rows):
        assert (r['subject'],r['run'],r['index'],r['true_label'])==(p['subject'],p['run'],p['index'],p['true_label'])
        for name,v in r['actions'].items():
            assert p['policies'][name]['action']==v['action']
            robot=p['policies'][name]['robot']
            assert p['policies'][name]['intent_success']==bool(robot and robot['success'] and v['action']==r['true_label'])
    save(out/'physical_audit.json',dict(verified_trials=len(rows),verified_policies=len(protocol['policies']),
        description='All decisions and intent-success flags match measured robot outcomes; shared outcomes are paired, not independent samples.'))
    print('Verified physical trials:',len(rows))
