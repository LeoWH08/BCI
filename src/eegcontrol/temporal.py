"""Causal trial-level decisions; overlapping windows are never independent votes."""
import numpy as np


def decide(windows, kind='temporal', threshold=.65, margin=0., confirmations=2):
    """Return one action and cue-relative decision time, or timeout at 4 seconds.

    Temporal evidence is the arithmetic mean of the observed probability vectors.
    This is a smoothing heuristic, not a calibrated posterior or an SPRT guarantee.
    Two successive aggregate leaders must agree and the current raw leader must
    agree too. No suffix after the first accepted decision is read.
    """
    total = np.zeros(4)
    previous = None
    count = 0
    for j, raw in enumerate(windows):
        if j >= 4:
            raise ValueError('At most four windows per trial')
        p = np.asarray(raw, dtype=float)
        if p.shape != (4,) or not np.isfinite(p).all() or (p < 0).any() or not np.isclose(p.sum(), 1):
            raise ValueError('Invalid probability vector')
        total += p
        mean = total / (j + 1)
        if kind in ('fixed', 'argmax'):
            if j != 3:
                continue
            label = int(mean.argmax())
            return (label, 4.) if kind == 'argmax' or mean[label] >= threshold else (-1, 4.)
        if kind not in ('temporal', 'legacy'):
            raise ValueError(kind)
        evidence = mean if kind == 'temporal' else p
        label = int(evidence.argmax())
        runner_up = np.sort(evidence)[-2]
        eligible = evidence[label] >= threshold and evidence[label] - runner_up >= margin
        if kind == 'temporal':
            eligible = eligible and p.argmax() == label
        count = count + 1 if eligible and previous == label else (1 if eligible else 0)
        previous = label if eligible else None
        if count >= confirmations:
            return label, 2.5 + .5*j
    return -1, 4.
