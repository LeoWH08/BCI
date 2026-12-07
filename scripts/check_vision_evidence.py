"""Re-evaluate executed localization estimates against deterministic scene setup.

Original benchmark also includes an independent diagnostic noisy camera read.
Store the executed-estimate error separately instead of conflating those draws.
"""
import json
from pathlib import Path
import numpy as np
from eegcontrol.robot import PandaWorld
root=Path('outputs/research/vision')
rows=json.loads((root/'trials.json').read_text()); truths={}
for seed in sorted({r['seed'] for r in rows}):
    with PandaWorld(seed=seed) as world:
        for color in ('red','blue','green'): truths[seed,color]=world.position(color)
for r in rows:
    r['diagnostic_observation_xy_error']=r.pop('localization_xy_error',r.get('diagnostic_observation_xy_error'))
    truth=truths[r['seed'],r['command']]
    r['initial_true_xyz_for_evaluation']=truth.tolist()
    estimate=r.get('perception',{}).get('estimated_xyz')
    r['executed_observation_xy_error']=float(np.linalg.norm(np.array(estimate)[:2]-truth[:2])) if estimate else None
(root/'trials.json').write_text(json.dumps(rows,indent=2))
summary=json.loads((root/'summary.json').read_text())
for key,stats in summary['vision'].items():
    es=[r['executed_observation_xy_error'] for r in rows if r['depth_noise']==float(key) and r['executed_observation_xy_error'] is not None]
    stats['diagnostic_mean_xy_error']=stats.pop('mean_xy_error',stats.get('diagnostic_mean_xy_error'))
    stats['executed_mean_xy_error']=float(np.mean(es)); stats['executed_max_xy_error']=float(np.max(es))
(root/'summary.json').write_text(json.dumps(summary,indent=2)); print(summary)
