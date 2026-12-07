import importlib.util
from pathlib import Path
import numpy as np


def test_all_trials_used_and_target_test_never_fitted(tmp_path,monkeypatch):
    path=Path(__file__).parents[1]/'scripts/openbmi_full_experiment.py'
    spec=importlib.util.spec_from_file_location('full_experiment_test',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.OUT=tmp_path
    labels=np.tile([0,1],50)
    def data(value):return np.full((100,4,1,2),value,dtype=np.float32)
    days=[dict(train_X=data(1),test_X=data(2),train_y=labels,test_y=labels),
          dict(train_X=data(3),test_X=data(99),train_y=labels,test_y=labels)]
    class Context:
        def __init__(self,d):self.d=d
        def __enter__(self):return self.d
        def __exit__(self,*args):pass
    monkeypatch.setattr(module.np,'load',lambda p:Context(days[0 if 'day1' in str(p) else 1]))
    fit_counts=[]
    class FakeModel:
        def fit(self,X,y):
            assert not (X==99).any(), 'Target test EEG entered training'
            assert len(X)==len(y)
            fit_counts.append(len(X)//4)
            return self
        def predict_proba(self,X):return np.tile([.4,.6],(len(X),1))
    monkeypatch.setattr(module,'research_decoder',lambda _:FakeModel())
    monkeypatch.setattr(module.joblib,'dump',lambda *args:None)
    result=module.prepare(37)
    assert fit_counts==[200,300,100,250]
    assert len(result['training_indices'])==200
    assert len(result['calibration_indices'])==100
    assert len(result['yt'])==100
    train=set(result['joint_train_day2_indices']);cal=set(result['joint_calibration_indices'])
    assert len(train)==len(cal)==50
    assert not train&cal and train|cal==set(range(100))
