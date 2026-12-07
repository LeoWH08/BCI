"""Read-only analysis of frozen confirmation results; generates report and figures."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eegcontrol.research import save

out=Path('outputs/personalization')
summary=json.loads((out/'confirmation_summary.json').read_text())
records=json.loads((out/'confirmation_trials.json').read_text())
names=['raw_fixed_tuned','raw_personal','temperature_personal','bias_personal','train60_fixed']
labels=['Global threshold','Personal threshold','Temperature + gate','Temperature/bias + gate','Train all 60 + gate']
fig,axs=plt.subplots(1,3,figsize=(15,4.6))
x=np.arange(len(names));bottom=np.zeros(len(names))
for key,label,color in [('correct','Correct','#238b45'),('wrong','Wrong','#cb4444'),('abstain','Abstain','#bdbdbd')]:
    v=np.array([summary['overall'][k][key] if key!='abstain' else 120-summary['overall'][k]['accepted'] for k in names])
    axs[0].bar(x,v,bottom=bottom,label=label,color=color)
    for i,n in enumerate(v):
        if n: axs[0].text(i,bottom[i]+n/2,str(n),ha='center',va='center',fontsize=9)
    bottom+=v
axs[0].set(ylabel='Trials (N = 120)',title='Execution decisions: all trial outcomes')
axs[0].set_xticks(x,labels,rotation=25,ha='right')
axs[0].legend(loc='upper center',bbox_to_anchor=(.5,1.19),ncol=3,fontsize=8)
prob_names=['raw','temperature','bias','train60']
axs[1].bar(np.arange(4),[summary['probability_metrics'][k]['brier'] for k in prob_names],color='#4776a8')
axs[1].set_xticks(np.arange(4),['Raw','Temperature','Temperature/bias','Train all 60'],rotation=25,ha='right')
axs[1].set(ylabel='Multiclass Brier score (lower is better)',title='Probability quality on held-out recordings')
for s,m in summary['per_subject'].items():
    a=m['raw_personal'];b=m['bias_personal']
    axs[2].plot([a['wrong'],b['wrong']],[a['correct'],b['correct']],'-',color='gray')
    axs[2].scatter(a['wrong'],a['correct'],color='#888888',marker='o')
    axs[2].scatter(b['wrong'],b['correct'],color='#238b45',marker='^')
    axs[2].annotate('S'+s,(b['wrong'],b['correct']),xytext=(4,5),textcoords='offset points',fontsize=9)
axs[2].set(xlabel='Wrong actions / 30 (lower is better)',ylabel='Correct tasks / 30 (higher is better)',
    title='Individual changes: circle → triangle',xlim=(0,20),ylim=(0,16))
fig.suptitle('Frozen confirmation S010–S013; personal threshold vs temperature + class-bias calibration',y=1.04)
fig.tight_layout();fig.savefig(out/'calibration_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

def category(r,k):
    a=r['actions'][k]
    return 'abstain' if a<0 else ('correct' if a==r['true_label'] else 'wrong')
transitions={a:{b:0 for b in ['correct','wrong','abstain']} for a in ['correct','wrong','abstain']}
for r in records: transitions[category(r,'raw_personal')][category(r,'bias_personal')]+=1
save(out/'diagnostics.json',dict(raw_personal_to_bias_personal=transitions,
    corrected_argmax=sum(r['actions']['raw_argmax']!=r['true_label'] and r['actions']['bias_argmax']==r['true_label'] for r in records),
    spoiled_argmax=sum(r['actions']['raw_argmax']==r['true_label'] and r['actions']['bias_argmax']!=r['true_label'] for r in records)))

physics_path=out/'physics_summary.json'
if physics_path.exists():
    ps=json.loads(physics_path.read_text())
    fig,ax=plt.subplots(figsize=(9,4))
    values=[100*ps[k]['correct_target_picks']/ps[k]['intended_picks'] for k in names]
    ax.bar(x,values,color=['#888888','#888888','#4776a8','#238b45','#7b65a4'])
    for i,k in enumerate(names): ax.text(i,values[i]+1,f"{ps[k]['correct_target_picks']}/{ps[k]['intended_picks']}",ha='center')
    ax.set_xticks(x,labels,rotation=20,ha='right')
    ax.set(ylabel='Correct target pick-and-place (%)',ylim=(0,100),title='Measured RGB-D robot outcomes; rejects count as unfinished tasks')
    fig.tight_layout();fig.savefig(out/'physical_comparison.png',dpi=180);plt.close(fig)
print('Generated confirmation charts and transition diagnostics.')
