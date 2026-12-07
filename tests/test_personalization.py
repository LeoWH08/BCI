import numpy as np
import pytest
from eegcontrol.personalization import PersonalCalibrator,crossfit,choose_threshold,actions


def sample():
    y=np.tile(np.arange(4),8)
    p=np.full((len(y),4),.02);p[np.arange(len(y)),(y+1)%4]=.94
    return p,y


def test_temperature_cannot_change_intended_class():
    p,y=sample()
    q=PersonalCalibrator(.1,False).fit(p,y).predict_proba(p)
    assert np.array_equal(q.argmax(axis=1),p.argmax(axis=1))
    assert np.allclose(q.sum(axis=1),1)
    assert np.isfinite(q).all()
    assert q.max(axis=1).mean()<p.max(axis=1).mean()


def test_crossfit_each_trial_held_out_once():
    p,y=sample();model,q,folds=crossfit(p,y)
    seen=[]
    for f in folds:
        assert not set(f['train']) & set(f['validation'])
        seen+=f['validation']
    assert sorted(seen)==list(range(len(y)))
    assert np.allclose(q.sum(axis=1),1)
    before=(model.temperature_,model.bias_.copy())
    model.predict_proba(p[::-1])
    assert model.temperature_==before[0] and np.array_equal(model.bias_,before[1])


def test_all_confident_wrong_has_abstain_fallback():
    p,y=sample()
    threshold=choose_threshold(p,y)
    assert (actions(p,threshold)==-1).all()


def test_invalid_inputs_rejected():
    with pytest.raises(ValueError): PersonalCalibrator().fit([[.1,.2,.3,.8]],[0])
