"""Fixed S002-S005 subset, four bounded file workers, official SHA256 checks."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from urllib.request import urlopen
import hashlib,json,time
from download_eeg import BASE,RUNS

SUBJECTS=(2,3,4,5)
ROOT=Path('data')
MIRROR='https://physionet-open.s3.amazonaws.com/eegmmidb/1.0.0/'

def main():
    sums=urlopen(MIRROR+'SHA256SUMS.txt',timeout=60).read().decode()
    hashes={s.split()[1].lstrip('./'):s.split()[0] for s in sums.splitlines()}
    def fetch(pair):
        subject,run=pair; rel=f'S{subject:03d}/S{subject:03d}R{run:02d}.edf'; path=ROOT/rel
        path.parent.mkdir(parents=True,exist_ok=True)
        expected=hashes[rel]
        if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            for attempt in range(3):
                try:
                    with urlopen(MIRROR+rel,timeout=90) as response: data=response.read(8_000_001)
                    if len(data)>8_000_000 or hashlib.sha256(data).hexdigest()!=expected:
                        raise ValueError('Size or checksum invalid: '+rel)
                    part=path.with_suffix('.part'); part.write_bytes(data); part.replace(path)
                    break
                except Exception:
                    if attempt==2: raise
                    time.sleep(2)
        return subject,dict(file=rel,url=BASE+rel,download_url=MIRROR+rel,sha256=expected,bytes=path.stat().st_size)
    by_subject={s:[] for s in SUBJECTS}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(fetch,(s,r)) for s in SUBJECTS for r in RUNS]
        for future in as_completed(futures):
            subject,record=future.result(); by_subject[subject].append(record)
            print(record['file'],record['bytes'],flush=True)
            if len(by_subject[subject])==len(RUNS):
                path=ROOT/f'S{subject:03d}_manifest.json'; part=path.with_suffix('.part')
                part.write_text(json.dumps(sorted(by_subject[subject],key=lambda r:r['file']),indent=2)); part.replace(path)
if __name__=='__main__': main()
