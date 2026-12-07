from pathlib import Path
import importlib.util
from types import SimpleNamespace
import numpy as np

spec=importlib.util.spec_from_file_location('openbmi_loader_test',Path(__file__).parents[1]/'scripts/openbmi_data.py')
loader=importlib.util.module_from_spec(spec);spec.loader.exec_module(loader)


def test_openbmi_windows_mapping_and_no_future_signal():
    rng=np.random.default_rng(0)
    x=rng.normal(size=(10000,len(loader.OPENBMI_CHANNELS)))
    args=dict(fs=1000,chan=np.array(loader.OPENBMI_CHANNELS),t=np.array([0,5000]),
        y_dec=np.array([1,2]),class_=np.array([['1','right'],['2','left']]))
    a,y,t,m=loader.extract(SimpleNamespace(x=x,**args))
    assert a.shape==(2,4,14,400)
    assert np.array_equal(y,[0,1]) and np.array_equal(t,[0,5000])
    assert m=={1:'right',2:'left'}
    changed=x.copy();changed[4000:]*=100
    b,*_=loader.extract(SimpleNamespace(x=changed,**args))
    assert np.array_equal(a[0],b[0])


def test_openbmi_event_ends_and_window_lengths():
    # A perturbation after 2.5s cannot alter the first decision window.
    x=np.zeros((10000,14));args=dict(fs=1000,chan=np.array(loader.OPENBMI_CHANNELS),
        t=np.array([0,5000]),y_dec=np.array([1,2]),class_=np.array([['1','right'],['2','left']]))
    a,*_=loader.extract(SimpleNamespace(x=x,**args))
    x[2500:4000]=100
    b,*_=loader.extract(SimpleNamespace(x=x,**args))
    assert np.array_equal(a[0,0],b[0,0])
    assert not np.array_equal(a[0,-1],b[0,-1])
