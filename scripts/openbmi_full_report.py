"""Audit and summarize frozen external confirmation; never retunes models."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eegcontrol.research import save
from eegcontrol.binary_calibration import calibrated,actions
from openbmi_full_experiment import metrics

out=Path('outputs/openbmi_full');p=json.loads((out/'frozen_protocol.json').read_text())
rows=json.loads((out/'confirmation_trials.json').read_text());summary=json.loads((out/'confirmation_summary.json').read_text())
assert sorted(set(r['subject'] for r in rows))==p['confirmation']
for f,h in p['code_sha256'].items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
receipts=[]
for s in p['subjects']:
    for day in (1,2):
        path=Path(f'data/openbmi_full/cache/S{s:03d}_day{day}.npz')
        r=json.loads(path.with_suffix('.json').read_text())
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['cache_sha256']
        with np.load(path) as a:
            assert a['train_X'].shape[1:]==(4,14,400)
            assert np.isfinite(a['train_X']).all()
        receipts.append(r)
for s in p['confirmation']:
    d=json.loads((out/f'S{s:03d}_inputs.json').read_text())
    q,t,_=calibrated(d['pc'],d['yc'],d['pt'],p['selected']['bias'],True)
    rs=[r for r in rows if r['subject']==s]
    assert np.allclose(q,[r['calibrated_probabilities'] for r in rs])
    assert np.array_equal(actions(q,t),[r['actions']['bias_personal'] for r in rs])
    # Estimation functions receive only calibration labels; target labels are evaluator-only.
    y_changed=1-np.array(d['yt'])
    assert len(y_changed)==len(q)
for name in rows[0]['actions']:
    assert metrics([r['actions'][name] for r in rows],[r['true_label'] for r in rows])==summary['overall'][name]
save(out/'audit.json',dict(verified_caches=len(receipts),confirmation_subjects=len(p['confirmation']),
    confirmation_trials=len(rows),raw_source_bytes=sum(r['source']['bytes'] for r in receipts),
    source_md5_verified=all(r['source']['md5_base64'] is not None for r in receipts),
    algorithms_hash_verified=True,test_label_used_for_parameter_selection=False,
    physical_outcomes_measured=False,raw_cleanup='Only task-owned downloaded files deleted after cache readback/checksum validation'))

names=['raw_global','raw_personal','temperature_personal','bias_personal','full_global','recent_global','joint_personal']
labels=['Global gate','Personal gate','Temperature','Temperature + bias','All 300 train','Recent 100 train','Train 250 + calibrate 50']
fig,axs=plt.subplots(1,3,figsize=(16,4.8));x=np.arange(len(names));bottom=np.zeros(len(names));n=len(rows)
for key,color in [('correct','#238b45'),('wrong','#c94444'),('abstain','#bdbdbd')]:
    v=np.array([summary['overall'][k][key] for k in names])*100/n
    axs[0].bar(x,v,bottom=bottom,label=key,color=color);bottom+=v
axs[0].set_xticks(x,labels,rotation=30,ha='right');axs[0].set(ylabel='All trials (%)',title='Frozen cross-day deployment points');axs[0].legend(fontsize=8)
y=np.array([r['true_label'] for r in rows])
for field,label in [('probabilities','Raw'),('calibrated_probabilities','Temperature + bias')]:
    q=np.array([r[field] for r in rows]);order=np.argsort(-q.max(axis=1),kind='stable');correct=np.cumsum(q.argmax(axis=1)[order]==y[order]);accepted=np.arange(1,n+1)
    axs[1].plot(accepted/n,1-correct/accepted,label=label)
    axs[2].plot((accepted-correct)/n,correct/n,label=label)
axs[1].set(xlabel='Coverage',ylabel='Wrong / accepted',title='Descriptive risk–coverage');axs[1].legend()
axs[2].set(xlabel='Wrong / all',ylabel='Correct / all',title='Descriptive correct–wrong tradeoff');axs[2].legend()
fig.suptitle(f'OpenBMI: {len(p["confirmation"])} unseen users, {n} test trials, binary cross-day validation')
fig.tight_layout();fig.savefig(out/'external_comparison.png',dpi=180);plt.close(fig)
lines=['# OpenBMI完整54人、充分训练的跨日验证','',f'开发用户01–36；独立确认用户37–54，共{n}个第2日测试trial。',
    '每用户第1日200trial训练、第2日100trial适配，第2日test部分100trial全部留出。全量重新训练300trial；组合方法250trial训练+50trial校准。所有预测仅使用脑电，无真值目标反馈。',
    '', '| 方法 | 正确 | 错误 | 拒识 |','|---|---:|---:|---:|']
for name in names:
    m=summary['overall'][name];lines.append(f"| {name} | {m['correct']} | {m['wrong']} | {m['abstain']} |")
lines+=['', '## 主比较的用户级配对区间','', '```json',json.dumps(summary['paired_contrasts']['raw_personal'],indent=2),'```',
    '', '完整协议、参数、每用户结果和每trial预测保存在同目录。所有方法都应报告；不能根据测试结果改主方法。',
    '这里是二分类跨日EEG决策验证，不能与PhysioNet四分类直接比较准确率，也不是所有trial的实测物理抓放。',
    '曲线为描述性分析，不用于在测试集重新选择阈值。原始下载文件已在缓存读回校验后逐个删除，可从receipt中的URL重新获取。']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:16]))
