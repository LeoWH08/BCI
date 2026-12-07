"""Audit personalized calibration independence, data integrity and robot outcomes."""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from eegcontrol.personalization import PersonalCalibrator,actions,choose_threshold
from eegcontrol.research import save,policy_metrics
from personalization_experiment import calibrated,hashes,arrays

out=Path('outputs/personalization')
protocol=json.loads((out/'frozen_protocol.json').read_text())
assert hashes()==protocol['code_sha256']
records=json.loads((out/'confirmation_trials.json').read_text())
parameters=json.loads((out/'personal_parameters.json').read_text())
verified_files=[];verified_subjects=[]
for subject in protocol['confirmation_subjects']:
    manifest=json.loads(Path(f'data/S{subject:03d}_manifest.json').read_text())
    for entry in manifest:
        assert hashlib.sha256((Path('data')/entry['file']).read_bytes()).hexdigest()==entry['sha256']
        verified_files.append(entry['file'])
    data=json.loads((out/f'S{subject:03d}_inputs.json').read_text())
    assert {r['run'] for r in data['calibration']}==set(protocol['calibration_runs'])
    assert {r['run'] for r in data['test']}==set(protocol['test_runs'])
    assert not set(protocol['train_runs'])&set(protocol['calibration_runs'])
    assert not (set(protocol['train_runs'])|set(protocol['calibration_runs']))&set(protocol['test_runs'])
    q,threshold,fitted=calibrated(data,protocol['selected']['bias'],True)
    rs=[r for r in records if r['subject']==subject]
    assert np.allclose(q,[r['calibrated_probabilities'] for r in rs])
    assert np.array_equal(actions(q,threshold),[r['actions']['bias_personal'] for r in rs])
    assert threshold==parameters[str(subject)]['bias']['threshold']
    # Negative control: even adversarially changed test labels cannot alter calibration.
    changed=copy.deepcopy(data)
    for r in changed['test']: r['true_label']=(r['true_label']+1)%4
    altered,t2,_=calibrated(changed,protocol['selected']['bias'],True)
    assert np.array_equal(q,altered) and t2==threshold
    # Saved calibration parameters alone reproduce predictions without any labels.
    restored=PersonalCalibrator()
    restored.temperature_=fitted['temperature'];restored.bias_=np.array(fitted['bias'])
    p,_=arrays(data,'test')
    assert np.array_equal(restored.predict_proba(p),q)
    validations=[]
    for f in fitted['folds']:
        assert not set(f['train'])&set(f['validation'])
        validations+=f['validation']
    assert sorted(validations)==list(range(len(data['calibration'])))
    verified_subjects.append(subject)
summary=json.loads((out/'confirmation_summary.json').read_text())
for name in records[0]['actions']:
    assert policy_metrics([r['actions'][name] for r in records],[r['true_label'] for r in records])==summary['overall'][name]
audit=dict(verified_edfs=len(verified_files),verified_subjects=verified_subjects,verified_trials=len(records),
    test_label_invariance=True,fold_disjointness=True,serialized_calibration_reproducible=True,code_sha256=hashes())
if (out/'physics_summary.json').exists():
    physical=json.loads((out/'physics_trials.json').read_text()); ps=json.loads((out/'physics_summary.json').read_text())
    assert len(physical)==len(records)==120
    for r,pr in zip(records,physical):
        assert (r['subject'],r['run'],r['index'],r['true_label'])==(pr['subject'],pr['run'],pr['index'],pr['true_label'])
        for name,a in r['actions'].items():
            v=pr['policies'][name];assert v['action']==a
            assert v['intent_success']==bool(v['robot'] and v['robot']['success'] and a==r['true_label'])
    for name in ps:
        assert ps[name]['correct_tasks']==sum(r['policies'][name]['intent_success'] for r in physical)
    audit['verified_physical_trials']=len(physical)
save(out/'audit.json',audit)
print(json.dumps(audit,indent=2))
