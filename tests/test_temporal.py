import numpy as np
import pytest
from eegcontrol.temporal import decide


def test_decision_cannot_read_future():
    def stream():
        yield [.8, .1, .05, .05]
        yield [.75, .15, .05, .05]
        raise AssertionError('Future window accessed after decision')
    assert decide(stream()) == (0, 3.)


def test_reversal_does_not_execute_stale_mean():
    assert decide([[.9,.04,.03,.03], [.1,.8,.05,.05]], threshold=.4) == (-1,4.)


def test_correlated_ambiguous_windows_do_not_gain_confidence():
    assert decide([[.4,.3,.2,.1]]*4, threshold=.65) == (-1,4.)


def test_fixed_baseline_waits_for_deadline():
    assert decide([[.8,.1,.05,.05]]*4, kind='fixed') == (0,4.)


def test_invalid_probabilities_are_rejected():
    with pytest.raises(ValueError):
        decide([[float('nan'),0,0,1]])
