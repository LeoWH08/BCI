"""Fixed S014-S043 extension, unchanged personalized algorithm and parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import personalization_experiment as experiment
from eegcontrol.research import save

OUT=Path('outputs/personalization_expanded')
SUBJECTS=list(range(14,44))


def freeze():
    if (OUT/'frozen_protocol.json').exists(): raise RuntimeError('Extension already frozen')
    source=Path('outputs/personalization/frozen_protocol.json')
    p=json.loads(source.read_text())
    assert p['code_sha256']==experiment.hashes()
    p['confirmation_subjects']=SUBJECTS
    p['extension']=dict(parent_protocol_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        selection='Thirty consecutive unseen IDs S014-S043; no replacement based on performance.',
        quality='EDF checksum, expected sample rate, finite signal and >=5 calibration trials/class. Any failure stops full evaluation for review; never silently omit.',
        outputs='Separate directory; original 4-person confirmation remains untouched.',
        experiment='No hyperparameter changes after original S010-S013 results. All original methods reported.',
        physics='Separate optional phase; EEG intent decisions are not measured physical successes until executed.')
    save(OUT/'frozen_protocol.json',p)
    print('Frozen',len(SUBJECTS),'subjects',SUBJECTS,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['freeze','download','confirm','physics'])
    args=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    experiment.OUT=OUT
    if args.phase=='freeze': freeze()
    elif args.phase=='download':
        assert (OUT/'frozen_protocol.json').exists()
        import download_cohort as download
        download.SUBJECTS=SUBJECTS;download.main()
    elif args.phase=='confirm': experiment.confirm()
    else: experiment.physics()
