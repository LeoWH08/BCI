"""Descriptive diagnostics and plots; never changes frozen decision parameters."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from eegcontrol.research import save

out=Path('outputs/temporal')
records=json.loads((out/'confirmation_trials.json').read_text())
summary=json.loads((out/'confirmation_summary.json').read_text())
names=['argmax','fixed_tuned','legacy_tuned','temporal_tuned']
labels=['Always execute','Fixed threshold','Consecutive windows','Temporal accumulation']
fig,axs=plt.subplots(1,3,figsize=(15,4.5))
x=np.arange(len(names))
bottom=np.zeros(len(names))
for key,label,color in [('correct','Correct intent','#238b45'),('wrong','Wrong intent','#cb4444'),('timeouts','Abstain','#bdbdbd')]:
    values=np.array([summary['overall'][k][key] for k in names])
    axs[0].bar(x,values,bottom=bottom,label=label,color=color)
    for i,v in enumerate(values):
        if v: axs[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center',fontsize=9)
    bottom+=values
axs[0].set(ylabel='Trials (N = 120)',title='Correct, wrong and abstained decisions')
axs[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,1.2),ncol=3)
axs[1].bar(x,[summary['overall'][k]['mean_decision_or_timeout_s'] for k in names],color='#4776a8')
axs[1].set(ylabel='Seconds from cue',ylim=(0,4.5),title='Decision time including abstention timeout')
for i,k in enumerate(names):
    axs[1].text(i,summary['overall'][k]['mean_decision_or_timeout_s']+.05,
                f"{summary['overall'][k]['mean_decision_or_timeout_s']:.2f}",ha='center')
physics_path=out/'physics_summary.json'
if physics_path.exists():
    physics=json.loads(physics_path.read_text())
    vals=[100*physics[k]['correct_target_picks']/physics[k]['intended_picks'] for k in names]
    axs[2].bar(x,vals,color='#7b65a4')
    axs[2].set(ylabel='Correct target pick-and-place (%)',ylim=(0,100),title='Measured robot outcomes (90 intended picks)')
    for i,k in enumerate(names):
        axs[2].text(i,vals[i]+2,f"{physics[k]['correct_target_picks']}/90",ha='center')
else:
    axs[2].text(.5,.5,'Physical evaluation pending',ha='center')
for ax in axs:
    ax.set_xticks(x,labels,rotation=22,ha='right')
fig.suptitle('Frozen new-subject confirmation: S006–S009; all methods use the same decoder',y=1.02)
fig.tight_layout();fig.savefig(out/'confirmation_comparison.png',dpi=180,bbox_inches='tight');plt.close(fig)

def category(r,name):
    a=r['actions'][name]['action']
    return 'abstain' if a<0 else ('correct' if a==r['true_label'] else 'wrong')

transitions={}
for base in ['fixed_tuned','legacy_tuned']:
    counts={a:{b:0 for b in ('correct','wrong','abstain')} for a in ('correct','wrong','abstain')}
    for r in records: counts[category(r,base)][category(r,'temporal_tuned')]+=1
    transitions[base]=counts

stable=[]
for r in records:
    p=np.array(r['window_probabilities']); leaders=p.argmax(axis=1)
    if (leaders==leaders[0]).all():
        stable.append(dict(subject=r['subject'],run=r['run'],index=r['index'],
            correct=bool(leaders[0]==r['true_label']),mean_confidence=float(p.mean(axis=0).max())))
diagnostics=dict(transitions=transitions,all_four_windows_same_leader=dict(n=len(stable),
    correct=sum(r['correct'] for r in stable),wrong=sum(not r['correct'] for r in stable),records=stable),
    interpretation='Stable predictions need not be correct; diagnostics are post-hoc and not an independent new method.')
save(out/'diagnostics.json',diagnostics)

# Illustrative first temporal pick and first abstention, selected without labels.
examples=[]
for kind,predicate in [('first_temporal_pick',lambda a:0<=a<3),('first_temporal_abstention',lambda a:a<0)]:
    r=next(r for r in records if predicate(r['actions']['temporal_tuned']['action']))
    examples.append(dict(selection=kind,**r))
fig,axs=plt.subplots(1,2,figsize=(11,4))
for ax,r in zip(axs,examples):
    p=np.array(r['window_probabilities']); avg=np.cumsum(p,axis=0)/np.arange(1,5)[:,None]
    time=np.array([2.5,3,3.5,4])
    for c,label in enumerate(['Red','Blue','Green','Home']):
        line,=ax.plot(time,avg[:,c],marker='o',label=label)
        ax.plot(time,p[:,c],ls=':',alpha=.35,color=line.get_color())
    action=r['actions']['temporal_tuned']
    ax.axhline(.725,color='gray',ls='--',label='Frozen threshold')
    if action['action']>=0: ax.axvline(action['time_s'],color='black',ls='--')
    ax.set(xlabel='Time from cue (s)',ylabel='Decoder score',ylim=(0,1),
        title=f"S{r['subject']:03d} R{r['run']:02d} trial {r['index']}: {category(r,'temporal_tuned')}")
axs[0].legend(fontsize=8)
fig.suptitle('Examples chosen by order, not correctness; solid = observed-prefix mean, dotted = raw window')
fig.tight_layout();fig.savefig(out/'decision_examples.png',dpi=180);plt.close(fig)
save(out/'example_manifest.json',examples)
print(json.dumps({k:v for k,v in diagnostics.items() if k!='all_four_windows_same_leader'},indent=2))
print('Stable four-window leaders:',len(stable),'correct',sum(r['correct'] for r in stable))
