"""Check experiment evidence against underlying predictions, physics and data."""
import hashlib,json
from pathlib import Path
root=Path('outputs/research')
count=0
for path in Path('data').glob('S*_manifest.json'):
    for row in json.loads(path.read_text()):
        file=Path('data')/row['file']
        assert hashlib.sha256(file.read_bytes()).hexdigest()==row['sha256']
        count+=1
rows=json.loads((root/'physics_trials.json').read_text())
assert len(rows)==120 and {r['subject'] for r in rows}=={2,3,4,5}
summary=json.loads((root/'physics_summary.json').read_text())['policies']
for policy in ('argmax','threshold','conformal_0.2'):
    accepted=sum(r['policies'][policy]['action']>=0 for r in rows)
    success=sum(r['policies'][policy]['intent_success'] for r in rows)
    wrong=sum(r['policies'][policy]['wrong_intent'] for r in rows)
    assert (accepted,success,wrong)==tuple(summary[policy][k] for k in ('accepted','intent_successes','wrong_intents'))
    for s in (2,3,4,5):
        records=json.loads((root/f'S{s:03d}_logcov_trials.json').read_text())
        physical=[r for r in rows if r['subject']==s]
        assert [r['actions'][policy] for r in records]==[r['policies'][policy]['action'] for r in physical]
for r in rows:
    for result in r['policies'].values():
        if result['robot'] and result['robot']['kind']=='pick_place':
            assert result['robot']['perception']['source']=='rgbd'
manifest=dict(audit='post-run data and result consistency; not a preregistration timestamp',
              verified_edfs=count,physical_trials=len(rows),source_sha256={})
for p in sorted(Path('src').rglob('*.py')):
    manifest['source_sha256'][str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(root/'audit.json').write_text(json.dumps(manifest,indent=2))
print(f'PASS: {count} official-checksummed EDF files; 120 trials; all three policies consistent; RGB-D sources verified.')
