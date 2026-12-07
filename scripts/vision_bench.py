"""Paired oracle/RGB-D benchmark; truth only for evaluating localization errors."""
import json
from pathlib import Path
import numpy as np
from eegcontrol.robot import PandaWorld

out=Path('outputs/research/vision'); out.mkdir(parents=True,exist_ok=True)
rows=[]
for noise in (0,.003):
    for seed in range(10):
        for color in ('red','blue','green'):
            with PandaWorld(seed=100+seed,perception='rgbd',depth_noise=noise) as world:
                obs=world.locator.observe(color)
                truth=world.position(color)
                error=float(np.linalg.norm(obs.xyz[:2]-truth[:2])) if obs else None
                result=world.execute(color)
            rows.append(dict(seed=100+seed,depth_noise=noise,localization_xy_error=error,**result))
            print(noise,seed,color,error,result['success'],flush=True)
            (out/'trials.json').write_text(json.dumps(rows,indent=2))
# Paired oracle controls on the same 10 seeds.
oracle=[]
for seed in range(10):
    for color in ('red','blue','green'):
        with PandaWorld(seed=100+seed) as w: oracle.append(dict(seed=100+seed,**w.execute(color)))
(out/'oracle.json').write_text(json.dumps(oracle,indent=2))
missing=[]
for color in ('red','blue','green'):
    with PandaWorld(seed=200,perception='rgbd') as w:
        w.p.removeBody(w.objects[color])  # physical scene setup, before action
        before=np.array([w.p.getJointState(w.arm,j)[0] for j in range(7)])
        result=w.execute(color)
        after=np.array([w.p.getJointState(w.arm,j)[0] for j in range(7)])
        assert not result['executed'] and np.array_equal(before,after)
        missing.append(result)
(out/'missing_targets.json').write_text(json.dumps(missing,indent=2))
summary=dict(oracle=dict(n=len(oracle),successes=sum(r['success'] for r in oracle)),
             vision={str(n):dict(n=sum(r['depth_noise']==n for r in rows),
                 successes=sum(r['success'] for r in rows if r['depth_noise']==n),
                 mean_xy_error=float(np.mean([r['localization_xy_error'] for r in rows if r['depth_noise']==n and r['localization_xy_error'] is not None]))) for n in (0,.003)},
             missing_target_rejections=len(missing))
(out/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
