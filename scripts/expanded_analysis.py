"""Descriptive curves and integrity checks for the frozen 30-user extension."""
import json
import hashlib
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eegcontrol.research import save,policy_metrics

out=Path('outputs/personalization_expanded')
p=json.loads((out/'frozen_protocol.json').read_text())
rows=json.loads((out/'confirmation_trials.json').read_text())
summary=json.loads((out/'confirmation_summary.json').read_text())
subjects=p['confirmation_subjects']
assert sorted(set(r['subject'] for r in rows))==subjects
assert not set(subjects)&set(range(1,14))
verified=0
for s in subjects:
    for r in json.loads(Path(f'data/S{s:03d}_manifest.json').read_text()):
        assert hashlib.sha256((Path('data')/r['file']).read_bytes()).hexdigest()==r['sha256']
        verified+=1
    data=json.loads((out/f'S{s:03d}_inputs.json').read_text())
    assert {r['run'] for r in data['calibration']}=={8,10}
    assert {r['run'] for r in data['test']}=={12,14}
for name in rows[0]['actions']:
    assert policy_metrics([r['actions'][name] for r in rows],[r['true_label'] for r in rows])==summary['overall'][name]
save(out/'audit.json',dict(subjects=subjects,verified_edfs=verified,trials=len(rows),
    test_labels_only_for_scoring=True,physical_outcomes_measured=False,
    limitation='Decision-success and target-correctness proxies; no claim that all expanded trials were physically executed.'))

names=['raw_fixed_tuned','raw_personal','temperature_personal','bias_personal','train60_fixed']
labels=['Global threshold','Personal threshold','Temperature + gate','Temperature/bias + gate','Train 60 + gate']
fig,axs=plt.subplots(1,3,figsize=(16,4.8))
x=np.arange(len(names));bottom=np.zeros(len(names))
for key,label,color in [('correct','Correct','#238b45'),('wrong','Wrong','#c94444'),('reject','Abstain','#bdbdbd')]:
    v=np.array([summary['overall'][k][key] if key!='reject' else len(rows)-summary['overall'][k]['accepted'] for k in names])
    axs[0].bar(x,100*v/len(rows),bottom=bottom,label=label,color=color)
    bottom+=100*v/len(rows)
axs[0].set_xticks(x,labels,rotation=25,ha='right');axs[0].set(ylabel='All trials (%)',title='Frozen deployed operating points')
axs[0].legend(fontsize=8)
y=np.array([r['true_label'] for r in rows]);curves={}
for field,label in [('probabilities','Raw 30-trial decoder'),('calibrated_probabilities','Temperature/bias'),('train60_probabilities','60-trial decoder')]:
    q=np.array([r[field] for r in rows]);confidence=q.max(axis=1);pred=q.argmax(axis=1)
    order=np.argsort(-confidence,kind='stable');correct=np.cumsum(pred[order]==y[order]);n=np.arange(1,len(y)+1)
    axs[1].plot(n/len(y),1-correct/n,label=label)
    axs[2].plot((n-correct)/len(y),correct/len(y),label=label)
    curves[field]=dict(coverage=(n/len(y)).tolist(),wrong_among_accepted=(1-correct/n).tolist(),
        correct_per_all=(correct/len(y)).tolist(),wrong_per_all=((n-correct)/len(y)).tolist())
axs[1].set(xlabel='Action coverage',ylabel='Wrong / accepted',title='Descriptive risk–coverage curve',ylim=(0,1))
axs[2].set(xlabel='Wrong / all trials',ylabel='Correct / all trials',title='Descriptive task tradeoff curve')
for ax in axs[1:]:ax.legend(fontsize=8)
fig.suptitle(f'Unchanged method; {len(subjects)} unseen users / {len(rows)} trials. Curves are descriptive, not test-selected gates.')
fig.tight_layout();fig.savefig(out/'expanded_comparison.png',dpi=180);plt.close(fig)
save(out/'descriptive_curves.json',dict(note='Pooled confidence ranking with exact-coverage prefixes; ties ordered stably. Not deployable per-user thresholds, not tuned test scores.',curves=curves))
individual=summary['per_subject'];win=loss=trade=tie=0
for m in individual.values():
    a=m['raw_personal'];b=m['bias_personal'];dc=b['correct']-a['correct'];dw=b['wrong']-a['wrong']
    if dc==0 and dw==0:tie+=1
    elif dc>=0 and dw<=0:win+=1
    elif dc<=0 and dw>=0:loss+=1
    else:trade+=1
save(out/'subject_outcomes.json',dict(pareto_improved=win,pareto_worsened=loss,tradeoff=trade,tied=tie))
lines=['# 30名新受试者扩展验证','',
    f'固定 S014–S043，共{len(rows)}个测试 trial；原算法和正则、阈值选择规则不变。所有30人纳入。',
    '', '| 方法 | 正确指令 | 错误指令 | 拒识 | 正确目标选择/应抓放trial |', '|---|---:|---:|---:|---:|']
for name in names:
    m=summary['overall'][name]
    lines.append(f"| {name} | {m['correct']} | {m['wrong']} | {len(rows)-m['accepted']} | {m['correct_picks']}/{m['intended_pick_trials']} |")
lines+=['', '这些是EEG决策结果；扩展队列尚未全量执行物理抓放，正确目标选择不能标作实测抓放成功率。',
    '',f'相对仅个人阈值，按用户统计：同时不劣且至少一项改善 {win} 人，反向退化 {loss} 人，一升一降 {trade} 人，相同 {tie} 人。',
    '', '## 配对不确定性（按用户重采样）','', '```json',json.dumps(summary['paired_contrasts']['raw_personal'],indent=2),'```',
    '', '## 概率质量','', '```json',json.dumps(summary['probability_metrics'],indent=2),'```',
    '', '冻结协议、逐trial、模型、个人校准参数、主体配对区间及SHA256审计保存在本目录。',
    '描述性曲线使用测试集全部阈值观察行为，不能反过来挑阈值并宣称独立测试改善。',
    '原来的4人确认与本轮队列单列，不能将小队列正结果替代本轮结果。']
(out/'RESULTS.md').write_text('\n'.join(lines)+'\n')
print('\n'.join(lines[:14]))
