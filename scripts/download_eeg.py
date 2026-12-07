"""Fetch only six imagery runs, with upstream SHA256 verification (about 16 MB)."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

BASE = 'https://physionet.org/files/eegmmidb/1.0.0/'
RUNS = (4, 6, 8, 10, 12, 14)

def download(subject=1, root=Path('data')):
    if not 1 <= subject <= 109:
        raise ValueError('subject must be 1..109')
    root.mkdir(parents=True, exist_ok=True)
    sums = urlopen(BASE + 'SHA256SUMS.txt', timeout=60).read().decode()
    expected = {line.split()[1].lstrip('./'): line.split()[0] for line in sums.splitlines()}
    records = []
    for run in RUNS:
        rel = f'S{subject:03d}/S{subject:03d}R{run:02d}.edf'
        path = root / rel
        path.parent.mkdir(exist_ok=True)
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected[rel]:
            with urlopen(BASE + rel, timeout=60) as r:
                data = r.read(8_000_001)
            if len(data) > 8_000_000:
                raise RuntimeError('Unexpected file size; refusing large download')
            if hashlib.sha256(data).hexdigest() != expected[rel]:
                raise RuntimeError('Checksum mismatch: ' + rel)
            tmp = path.with_suffix('.part')
            tmp.write_bytes(data)
            tmp.replace(path)
        records.append(dict(file=rel, url=BASE+rel, sha256=expected[rel], bytes=path.stat().st_size))
        print(rel, path.stat().st_size, flush=True)
    (root / f'S{subject:03d}_manifest.json').write_text(json.dumps(records, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--subject', type=int, default=1)
    p.add_argument('--root', type=Path, default=Path('data'))
    a = p.parse_args(); download(a.subject, a.root)
