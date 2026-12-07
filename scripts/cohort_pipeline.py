"""Process fixed cohort as downloads complete, one CPU training job at a time."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import time
from pathlib import Path
from eegcontrol.research import evaluate_subject,aggregate
out=Path('outputs/research')
for subject in (2,3,4,5):
    deadline=time.monotonic()+1800
    while not Path(f'data/S{subject:03d}_manifest.json').exists():
        if time.monotonic()>deadline: raise TimeoutError(f'S{subject:03d} download incomplete')
        time.sleep(5)
    evaluate_subject(subject,out)
aggregate(out,[2,3,4,5])
