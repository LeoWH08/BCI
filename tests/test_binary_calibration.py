import numpy as np
import pytest
from eegcontrol.binary_calibration import BinaryCalibrator,calibrated,actions,choose


def test_binary_temperature_preserves_ranking_and_reduces_overconfidence():
    p=np.array([[.99,.01],[.01,.99]]*15);y=np.tile([1,0],15)
    q=BinaryCalibrator(.1,False).fit(p,y).predict_proba(p)
    assert np.array_equal(p.argmax(axis=1),q.argmax(axis=1))
    assert np.allclose(q.sum(axis=1),1)
    assert q.max(axis=1).mean()<p.max(axis=1).mean()


def test_calibration_predict_does_not_change_fitted_parameters():
    p=np.array([[.8,.2],[.3,.7]]*15);y=np.tile([0,1],15)
    q,t,m=calibrated(p,y,p,.1,True)
    assert q.shape==(30,2) and np.allclose(q.sum(axis=1),1)
    r=BinaryCalibrator();r.temperature_=m['temperature'];r.bias_=m['bias']
    assert np.allclose(r.predict_proba(p),q)
    assert np.array_equal(actions(q,t),actions(r.predict_proba(p),t))


def test_wrong_confident_predictions_can_be_rejected():
    p=np.array([[.99,.01],[.01,.99]]*15);y=np.tile([1,0],15)
    assert (actions(p,choose(p,y))<0).all()


def test_dummy_four_class_input_rejected():
    with pytest.raises(ValueError):BinaryCalibrator().fit(np.ones((4,4))/4,[0,1,0,1])
