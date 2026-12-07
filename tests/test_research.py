import numpy as np
import pytest
from eegcontrol.uncertainty import IntentSet
from eegcontrol.decoders import LogCovariance,FilterBankCSP


def test_finite_sample_quantile_and_no_false_empty_certainty():
    p=np.tile([.7,.1,.1,.1],(4,1)); y=np.zeros(4,dtype=int)
    cp=IntentSet(.1).fit(p,y)
    assert np.isinf(cp.q_)  # Cannot estimate 90% quantile with n=4
    assert cp.predict(p).all()
    assert np.all(cp.actions(p)==-1)
    cp=IntentSet(.4).fit(p,y)
    assert cp.rank_==3 and cp.q_==pytest.approx(.3)
    assert np.all(cp.actions(p)==0)
    assert cp.actions([[.25]*4]).item()==-1  # empty set is not a command


def test_scene_cannot_reinterpret_or_promote_ambiguous_intent():
    cp=IntentSet(.2).fit(np.tile([.8,.1,.05,.05],(10,1)),np.zeros(10,dtype=int))
    assert cp.actions([[.9,.05,.03,.02]],[[False,True,True,True]]).item()==-1
    cp.q_=.9
    assert cp.actions([[.5,.3,.1,.1]],[[True,False,False,False]]).item()==-1


def test_calibration_scores_not_changed_by_test_predictions():
    cp=IntentSet(.2).fit(np.tile([.7,.1,.1,.1],(30,1)),np.zeros(30,dtype=int))
    before=cp.scores_.copy(); q=cp.q_
    cp.predict([[.1,.7,.1,.1]])
    assert cp.q_==q
    np.testing.assert_array_equal(before,cp.scores_)
    with pytest.raises(ValueError): cp.predict([[np.nan,0,0,1]])


def test_covariance_features_finite_and_scale_invariant():
    x=np.random.default_rng(4).normal(size=(8,15,320))*1e-6
    transform=LogCovariance().fit(x)
    a=transform.transform(x); b=transform.transform(x*20)
    assert a.shape==(8,120) and np.isfinite(a).all()
    np.testing.assert_allclose(a,b,atol=1e-10)


def test_rgbd_uses_pixels_and_rejects_missing_target():
    from eegcontrol.robot import PandaWorld
    with PandaWorld(seed=222,perception='rgbd') as w:
        obs=w.locator.observe('red')
        assert obs is not None
        assert np.linalg.norm(obs.xyz[:2]-w.position('red')[:2])<.01
        w.p.removeBody(w.objects['red'])
        before=w.ticks
        result=w.execute('red')
        assert not result['executed'] and w.ticks==before


def test_multiple_same_color_objects_are_not_silently_selected():
    from eegcontrol.robot import PandaWorld
    with PandaWorld(seed=222,perception='rgbd') as w:
        w.p.changeVisualShape(w.objects['blue'],-1,rgbaColor=[.85,.12,.12,1])
        assert w.locator.observe('red') is None


def test_research_calibration_split_is_isolated():
    from pathlib import Path
    from eegcontrol.eeg import load_trials
    if not Path('data/S002_manifest.json').exists(): pytest.skip('Download cohort first')
    trials=load_trials(subject=2)
    split=[{(t.run,t.index) for t in trials if t.run in runs} for runs in [(4,6),(8,10),(12,14)]]
    assert all(len(s)==30 for s in split)
    assert not (split[0]&split[1] or split[0]&split[2] or split[1]&split[2])
