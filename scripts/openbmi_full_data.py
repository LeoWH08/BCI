"""Bounded sequential OpenBMI download/cache extraction. Never deletes user data."""
import base64
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
from scipy.io import loadmat
from scipy.signal import butter,sosfilt
from eegcontrol.eeg import CHANNELS
from eegcontrol.research import save

BASE='https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets/live/pub/10.5524/100001_101000/100542/'
ROOT=Path('data/openbmi_full')
OPENBMI_CHANNELS=tuple(c for c in CHANNELS if c!='FCZ')


def url(subject,session):
    return f'{BASE}session{session}/s{subject}/sess{session:02d}_subj{subject:02d}_EEG_MI.mat'


def metadata(subject,session):
    with urlopen(Request(url(subject,session),method='HEAD'),timeout=60) as r:
        return dict(bytes=int(r.headers['Content-Length']),md5_base64=r.headers.get('x-amz-meta-md5chksum'),url=url(subject,session))


def text(value):
    if isinstance(value,np.ndarray): return str(value.squeeze().item())
    return str(value)


def extract(run):
    fs=int(run.fs)
    if fs!=1000: raise ValueError(f'Unexpected sample rate {fs}')
    names=[text(v).upper().strip() for v in np.ravel(run.chan)]
    picks=[names.index(c) for c in OPENBMI_CHANNELS]
    signal=np.asarray(run.x[:,picks],dtype=np.float64).T*1e-6
    if not np.isfinite(signal).all(): raise ValueError('Nonfinite signal')
    filtered=sosfilt(butter(4,[8,30],btype='bandpass',fs=fs,output='sos'),signal,axis=-1)
    del signal
    starts=np.asarray(run.t,dtype=int).ravel()
    labels=np.asarray(run.y_dec,dtype=int).ravel()
    if len(starts)!=len(labels) or set(labels)!={1,2}: raise ValueError('Unexpected event classes')
    # MOABB uses t directly as a zero-based array index. Validate embedded class map.
    mapping={}
    for v,c in np.asarray(run.class_,dtype=object).reshape(-1,2):
        mapping[int(np.asarray(v).squeeze())]=text(c).lower()
    if not ('right' in mapping[1] and 'left' in mapping[2]): raise ValueError(f'Unexpected class map {mapping}')
    epochs=[]
    for start in starts:
        if start<0 or start+4000>filtered.shape[1]: raise ValueError('Incomplete event; no silent dropping')
        # Causal thinning of already low-pass-filtered EEG, 1000→200 Hz.
        epoch=filtered[:,start:start+4000:5]
        epochs.append(np.stack([epoch[:,end-400:end] for end in (500,600,700,800)]))
    return np.asarray(epochs,dtype=np.float32),labels-1,starts,mapping


def process(subject,session,meta):
    cache=ROOT/'cache'/f'S{subject:03d}_day{session}.npz'
    receipt=cache.with_suffix('.json')
    if cache.exists() and receipt.exists():
        r=json.loads(receipt.read_text())
        if hashlib.sha256(cache.read_bytes()).hexdigest()!=r['cache_sha256']: raise ValueError('Cached data checksum mismatch')
        return
    if shutil.disk_usage(ROOT).free<8*1024**3: raise RuntimeError('Need at least 8 GiB free')
    if meta['bytes']>1_500_000_000: raise RuntimeError('File exceeds 1.5 GB cap')
    incoming=ROOT/'incoming'/f'sess{session:02d}_subj{subject:02d}_EEG_MI.mat.part'
    marker=incoming.with_suffix('.transfer.json')
    if marker.exists():
        prefix=json.loads(marker.read_text())['contiguous_prefix']
        with incoming.open('r+b') as f:f.truncate(prefix)
    # Only the approved task-owned incoming path is ever removed after validation.
    if not incoming.exists() or incoming.stat().st_size!=meta['bytes']:
        prefix=incoming.stat().st_size if incoming.exists() else 0
        save(marker,dict(contiguous_prefix=prefix))
        # Previous sequential prefix can be resumed; each range has its own fd.
        with incoming.open('ab') as f:f.truncate(meta['bytes'])
        ranges=[(a,min(a+8*1024*1024,meta['bytes'])-1) for a in range(prefix,meta['bytes'],8*1024*1024)]
        def fetch(interval):
            a,b=interval
            for attempt in range(3):
                try:
                    req=Request(meta['url'],headers={'Range':f'bytes={a}-{b}'})
                    with urlopen(req,timeout=90) as r:
                        if r.status!=206:raise ValueError('Server did not honor range')
                        block=r.read(b-a+2)
                    if len(block)!=b-a+1:raise ValueError('Incomplete range')
                    with incoming.open('r+b') as f:f.seek(a);f.write(block)
                    return
                except Exception:
                    if attempt==2:raise
                    time.sleep(1)
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(fetch,ranges))
        except Exception:
            # Sparse parallel suffix is not a contiguous resumable prefix.
            with incoming.open('r+b') as f:f.truncate(prefix)
            raise
        marker.unlink()
    if incoming.stat().st_size!=meta['bytes']: raise ValueError('Truncated download')
    md5=hashlib.md5();sha=hashlib.sha256()
    with incoming.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):md5.update(b);sha.update(b)
    if meta['md5_base64'] and base64.b64encode(md5.digest()).decode()!=meta['md5_base64']:
        raise ValueError('Official MD5 mismatch')
    keys=['EEG_MI_train','EEG_MI_test']
    mat=loadmat(incoming,variable_names=keys,simplify_cells=True)
    payload={};counts={}
    from types import SimpleNamespace
    for key in keys:
        r=mat[key];r['class_']=r['class']
        X,y,t,mapping=extract(SimpleNamespace(**r))
        split='train' if key.endswith('train') else 'test'
        payload.update({split+'_X':X,split+'_y':y,split+'_t':t})
        counts[split]=dict(n=len(y),class_counts=np.bincount(y,minlength=2).tolist(),mapping=mapping)
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,**payload)
    with np.load(cache) as check:
        for key,v in payload.items():assert np.array_equal(check[key],v)
    save(receipt,dict(subject=subject,session=session,source=meta,source_sha256=sha.hexdigest(),
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),counts=counts,
        channels=list(OPENBMI_CHANNELS),event_index='MOABB direct t indexing',raw_deleted_after_validation=True))
    incoming.unlink()
    print('Cached',subject,session,counts,flush=True)


def main():
    ROOT.mkdir(parents=True,exist_ok=True);(ROOT/'incoming').mkdir(exist_ok=True)
    (ROOT/'cache').mkdir(exist_ok=True)
    # Only old day2 caches contain both fields; day1 must be fetched in full.
    for subject in range(1,19):
        source=Path(f'data/openbmi/cache/S{subject:03d}_day2.npz')
        dest=ROOT/'cache'/source.name
        if source.exists() and not dest.exists():
            receipt=json.loads(source.with_suffix('.json').read_text())
            assert hashlib.sha256(source.read_bytes()).hexdigest()==receipt['cache_sha256']
            with np.load(source) as a:
                if not {'train_X','train_y','test_X','test_y'}.issubset(a.files):raise ValueError('Incomplete reuse cache')
            shutil.copy2(source,dest)
            shutil.copy2(source.with_suffix('.json'),dest.with_suffix('.json'))
            print('Reused verified complete day2 cache',subject,flush=True)
    protocol=Path('outputs/openbmi_full/data_protocol.json')
    if not protocol.exists():
        save(protocol,dict(subjects=list(range(1,55)),development=list(range(1,37)),confirmation=list(range(37,55)),
            approved_download_bytes_cap=80_000_000_000,train='Day1 train and test all 200',
            calibration='Day2 train all 100',test='Day2 test all 100',decision_seconds=4,
            exclusion='Stop on missing/invalid data; never omit by accuracy',
            raw_policy='Task-owned incoming file deleted only after validated cache and receipt; no preexisting user data removed'))
    plan=Path('outputs/openbmi_full/download_plan.json')
    if not plan.exists():
        with ThreadPoolExecutor(max_workers=4) as pool:
            entries=list(pool.map(lambda sd:dict(subject=sd[0],session=sd[1],**metadata(*sd)),
                [(s,d) for s in range(1,55) for d in (1,2)]))
        total=sum(r['bytes'] for r in entries)
        save(plan,dict(entries=entries,total_bytes=total))
    plan_data=json.loads(plan.read_text())
    if plan_data['total_bytes']>80_000_000_000:raise RuntimeError('Full dataset 80 GB ceiling exceeded')
    for entry in plan_data['entries']:process(entry['subject'],entry['session'],entry)


if __name__=='__main__':main()
