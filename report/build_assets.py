"""Build report figures and tables solely from checked-in experimental records."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'report';FIG=HERE/'figures';FIG.mkdir(parents=True,exist_ok=True)
s=json.loads((ROOT/'outputs/openbmi_full/confirmation_summary.json').read_text())
names=['raw_argmax','bias_argmax','joint_argmax','full_argmax']
labels=['Day 1 only\n200 train','Personal calibration\n200 train + 100 calibrate',
        'Update + calibrate\n250 train + 50 calibrate','Retrain all\n300 train']
colors=['#9aa5b1','#4786b5','#9271af','#25956b']
fig,axs=plt.subplots(1,2,figsize=(11.8,3.9))
v=[100*s['overall'][k]['correct_rate'] for k in names]
axs[0].bar(range(4),v,color=colors,width=.65)
for i,value in enumerate(v):axs[0].text(i,value+1,f'{value:.2f}%',ha='center',fontsize=10)
axs[0].set(ylim=(0,85),ylabel='Unconditional classification accuracy (%)',title='A. No abstention: same 1,800 held-out trials')
axs[0].set_xticks(range(4),labels,fontsize=8)
sub=s['per_subject']
for i,(subject,m) in enumerate(sub.items()):
    a=100*m['raw_argmax']['correct_rate'];b=100*m['full_argmax']['correct_rate']
    axs[1].plot([0,1],[a,b],color='#25956b' if b>a else '#c34a4a',alpha=.6,marker='o',lw=1)
axs[1].set(xticks=[0,1],xticklabels=['Day 1 only','Retrain all'],ylabel='Per-user accuracy (%)',ylim=(0,105),
    title='B. Paired changes across 18 confirmation users',xlim=(-.2,1.2))
fig.tight_layout();fig.savefig(FIG/'final_accuracy.pdf');fig.savefig(FIG/'final_accuracy.png',dpi=180);plt.close(fig)

gate=['raw_personal','bias_personal','joint_personal','full_global']
labels_gate=['Personal gate','Calibrate + gate','Update/calibrate + gate','Retrain + global gate']
fig,ax=plt.subplots(figsize=(9.2,3.2));bottom=np.zeros(4)
for key,label,color in [('correct','Correct intent','#25956b'),('wrong','Wrong intent','#c34a4a'),('abstain','Abstain','#c7cdd3')]:
    a=np.array([s['overall'][k][key] for k in gate])
    ax.barh(np.arange(4),a,left=bottom,label=label,color=color,height=.62)
    for i,n in enumerate(a):
        if n:ax.text(bottom[i]+n/2,i,str(n),ha='center',va='center',fontsize=10)
    bottom+=a
ax.set(yticks=np.arange(4),yticklabels=labels_gate,xlabel='Trials (total 1,800)',xlim=(0,1800));ax.invert_yaxis()
ax.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.18),frameon=False)
fig.tight_layout();fig.savefig(FIG/'final_decisions.pdf');plt.close(fig)

fig,ax=plt.subplots(figsize=(11.5,2.4));ax.set_xlim(0,12);ax.set_ylim(0,2);ax.axis('off')
boxes=[('Recorded EEG','Causal replay'),('Intent decoder','User-specific model'),('Decision policy','Execute or abstain'),('Robot controller','Locate, grasp, place')]
for i,(title,detail) in enumerate(boxes):
    x=.15+i*3
    ax.add_patch(FancyBboxPatch((x,.7),2.6,.95,boxstyle='round,pad=0.08',facecolor='#eef3f8',edgecolor='#385670',lw=1.2))
    ax.text(x+1.3,1.28,title,ha='center',fontsize=12,weight='bold');ax.text(x+1.3,.97,detail,ha='center',fontsize=10)
    if i<3:ax.annotate('',xy=(x+2.91,1.18),xytext=(x+2.7,1.18),arrowprops=dict(arrowstyle='->',lw=1.5))
ax.text(6,.2,'Independent evaluator: true intent + physical outcome; labels never enter robot decisions',ha='center',fontsize=10,color='#555555')
fig.tight_layout(pad=.3);fig.savefig(FIG/'workflow.pdf');plt.close(fig)

rng=np.random.default_rng(20261207);deltas={}
for k in names[1:]:
    d=np.array([m[k]['correct_rate']-m['raw_argmax']['correct_rate'] for m in sub.values()])
    boot=d[rng.integers(0,len(d),(20000,len(d)))].mean(axis=1)
    deltas[k]=dict(mean_percentage_points=float(100*d.mean()),
        subject_bootstrap95_percentage_points=(100*np.quantile(boot,[.025,.975])).tolist(),
        improved=int((d>0).sum()),tied=int((d==0).sum()),worsened=int((d<0).sum()))
(HERE/'paired_accuracy_differences.json').write_text(json.dumps(deltas,indent=2)+'\n')
tex=['\\begin{tabular}{lrrr}\\toprule','Method & Correct / 1,800 & Accuracy & Change \\\\ \\midrule']
display=['Day 1 model (200 train)','Personal calibration (200 + 100)','Update + calibration (250 + 50)','Retrain all (300 train)']
base=s['overall']['raw_argmax']['correct_rate']
for k,label in zip(names,display):
    m=s['overall'][k];delta=100*(m['correct_rate']-base)
    tex.append(f"{label} & {m['correct']} & {100*m['correct_rate']:.2f}\\% & {delta:+.2f} pp \\\\")
tex+=['\\bottomrule\\end{tabular}']
(HERE/'accuracy_table.tex').write_text('\n'.join(tex)+'\n')
tex=['\\begin{tabular}{lrrrr}\\toprule','Method & Correct & Wrong & Abstain & Correct/all \\\\ \\midrule']
for k,label in zip(gate,labels_gate):
    m=s['overall'][k]
    tex.append(f"{label} & {m['correct']} & {m['wrong']} & {m['abstain']} & {100*m['correct_rate']:.2f}\\% \\\\")
tex+=['\\bottomrule\\end{tabular}']
(HERE/'decision_table.tex').write_text('\n'.join(tex)+'\n')
tex=['\\begin{tabular}{lrrrr}\\toprule','User & Day 1 & Calibration & Joint & Retrain all \\\\ \\midrule']
for subject,m in sub.items():
    tex.append('S'+subject+' & '+' & '.join(f"{100*m[k]['correct_rate']:.0f}\\%" for k in names)+' \\\\')
tex+=['\\bottomrule\\end{tabular}']
(HERE/'subject_table.tex').write_text('\n'.join(tex)+'\n')
print(json.dumps(deltas,indent=2))
