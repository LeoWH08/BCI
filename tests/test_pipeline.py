import numpy as np
import pytest
from eegcontrol.eeg import CausalFilter, CommandGate, ReplayDecoder, CHANNELS, decode_trial


def test_causal_filter_chunk_equivalence_and_future_independence():
    x=np.random.default_rng(1).normal(size=(15,1000))
    whole=CausalFilter(15).push(x)
    f=CausalFilter(15)
    chunks=np.concatenate([f.push(x[:,i:i+17]) for i in range(0,1000,17)],axis=1)
    np.testing.assert_allclose(whole,chunks,atol=1e-12)
    changed=x.copy(); changed[:,600:]*=100
    np.testing.assert_array_equal(whole[:,:600],CausalFilter(15).push(changed)[:,:600])


def test_gate_rejects_noise_resets_streak_and_emits_once():
    gate=CommandGate(.7)
    a=np.array([.9,.04,.03,.03]); b=np.array([.04,.9,.03,.03])
    assert gate.update(a) is None
    assert gate.update(np.ones(4)/4) is None
    assert gate.update(a) is None
    assert gate.update(b) is None
    assert gate.update(b)=='blue'
    for _ in range(5): assert gate.update(a) is None
    assert CommandGate().update(np.full(4,np.nan)) is None


class FakeModel:
    def __init__(self): self.windows=[]
    def predict_proba(self,x):
        self.windows.append(x.copy()); return np.array([[.9,.04,.03,.03]])


def test_replay_consumes_only_available_samples_and_no_labels():
    model=FakeModel(); decoder=ReplayDecoder(model)
    assert decoder.push(np.ones((len(CHANNELS),399)))==[]
    events=decoder.push(np.ones((len(CHANNELS),1)))
    assert len(events)==1 and events[0][0]==2.5
    assert model.windows[0].shape==(1,15,320)
    result=decode_trial(FakeModel(),np.ones((15,640)))
    assert result['command']=='red' and result['latency_s']==3.0
    assert len(result['windows'])==4
    assert sum(w['command'] is not None for w in result['windows'])==1


def test_real_physics_grasp_and_release():
    from eegcontrol.robot import PandaWorld
    with PandaWorld(seed=17) as world:
        result=world.execute('blue')
        assert result['success']
        assert result['lift_z']>.15
        assert all(c>0 for c in result['finger_contacts'])
        assert result['remaining_robot_contacts']==0
        assert result['final_speed']<.05
        with pytest.raises(ValueError): world.execute('invalid')


def test_dataset_protocol_has_disjoint_runs_and_all_classes():
    from pathlib import Path
    from eegcontrol.eeg import load_trials, training_arrays
    if not Path('data/S001/S001R14.edf').exists():
        pytest.skip('Run downloader first')
    trials=load_trials()
    train=[t for t in trials if t.run<12]; test=[t for t in trials if t.run>=12]
    assert {t.run for t in train}.isdisjoint({t.run for t in test})
    assert {t.label for t in train}=={0,1,2,3}
    assert {t.label for t in test}=={0,1,2,3}
    x,y=training_arrays(train)
    assert len(x)==len(train)*4 and x.shape[1:]==(15,320)
    assert np.isfinite(x).all()
