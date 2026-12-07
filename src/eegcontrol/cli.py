import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, cohen_kappa_score
from .eeg import load_trials, make_decoder, training_arrays, decode_trial, LABELS, COMMANDS


def save(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def scores(trials,records):
    y=[t.label for t in trials]; pred=[r['prediction'] for r in records]
    accepted=[(t,r) for t,r in zip(trials,records) if r['command'] is not None]
    correct=sum(r['command']==COMMANDS[t.label] for t,r in accepted)
    return dict(n_trials=len(y),accuracy=float(accuracy_score(y,pred)),
        balanced_accuracy=float(balanced_accuracy_score(y,pred)),kappa=float(cohen_kappa_score(y,pred)),
        confusion_matrix=confusion_matrix(y,pred,labels=range(4)).tolist(),
        accepted=len(accepted),coverage=len(accepted)/len(y),
        accepted_command_accuracy=correct/len(accepted) if accepted else None,
        correct_commands_per_all_trials=correct/len(y))

def train(args):
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    trials=load_trials(Path(args.data),args.subject)
    train_trials=[t for t in trials if t.run in (4,6,8,10)]
    test_trials=[t for t in trials if t.run in (12,14)]
    report={'subject':args.subject,'labels':LABELS,'commands':COMMANDS,
            'train_runs':[4,6,8,10],'test_runs':[12,14], 'train_trials':len(train_trials),
            'test_trials':len(test_trials),'threshold':args.threshold,
            'protocol':'within-subject held-out runs; causal 8-30 Hz; 2 s windows; two-window gate',
            'selected_model':'csp','selection':'CSP fixed a priori; power is a comparison, not test-driven selection',
            'models':{}}
    for name in ('power','csp'):
        model=make_decoder(name); model.fit(*training_arrays(train_trials))
        records=[dict(run=t.run,index=t.index,true_label=t.label,**decode_trial(model,t.eeg,args.threshold)) for t in test_trials]
        report['models'][name]=scores(test_trials,records)
        report['models'][name]['threshold_sweep']={}
        for threshold in (.25,.5,.65,.8,.95):
            results=[decode_trial(model,t.eeg,threshold) for t in test_trials]
            report['models'][name]['threshold_sweep'][str(threshold)]=scores(test_trials,results)
        save(out/f'{name}_predictions.json',records)
        joblib.dump(dict(model=model,subject=args.subject,threshold=args.threshold,train_runs=[4,6,8,10]),out/f'{name}.joblib')
    save(out/'eeg_metrics.json',report)
    plot_report(report,out)
    print(json.dumps(report,indent=2))

def plot_report(report,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    for ax,(name,result) in zip(axs,report['models'].items()):
        cm=np.array(result['confusion_matrix']); ax.imshow(cm,cmap='Blues',vmin=0)
        for i in range(4):
            for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',va='center')
        ax.set(xticks=range(4),yticks=range(4),xticklabels=['L','R','Hands','Feet'],
               yticklabels=['L','R','Hands','Feet'],xlabel='Predicted',ylabel='Actual',
               title=f'{name} | held-out accuracy {result["accuracy"]:.1%}')
    fig.tight_layout(); fig.savefig(out/'confusion_matrices.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for name,result in report['models'].items():
        vals=list(result['threshold_sweep'].values())
        ax.plot([v['coverage'] for v in vals],[v['accepted_command_accuracy'] for v in vals],'o-',label=name)
    ax.set(xlabel='Accepted / all trials',ylabel='Correct / accepted commands',xlim=(0,1.05),ylim=(0,1.05),
           title='Descriptive test-set threshold sweep (not tuning)')
    ax.legend(); fig.tight_layout(); fig.savefig(out/'coverage_accuracy.png',dpi=180); plt.close(fig)

def evaluate(args):
    from .robot import PandaWorld
    artifact=joblib.load(args.model)
    trials=[t for t in load_trials(Path(args.data),artifact['subject']) if t.run in (12,14)]
    if args.limit: trials=trials[:args.limit]
    threshold=artifact['threshold'] if args.threshold is None else args.threshold
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    rows=[]; videos=0
    for i,t in enumerate(trials):
        decoded=decode_trial(artifact['model'],t.eeg,threshold)
        row=dict(run=t.run,index=t.index,true_label=LABELS[t.label],expected_command=COMMANDS[t.label],**decoded)
        cmd=decoded['command']
        row['robot']=None; row['intent_task_success']=False
        if cmd:
            video=out/f'trial_{i:02d}_{cmd}.mp4' if videos<args.videos else None
            if video: videos+=1
            caption=f'run {t.run} trial {t.index} | decoded command: {cmd} | accepted at {decoded["latency_s"]:.1f}s'
            with PandaWorld(seed=args.seed+i,video=video,caption=caption,perception=args.perception, eeg_context=dict(subject=artifact['subject'],signal=t.eeg[5].tolist(),
                    probabilities=np.mean([w['probabilities'] for w in decoded['windows']],axis=0).tolist(),command=cmd)) as world:
                row['robot']=world.execute(cmd)
                if video:
                    from PIL import Image
                    Image.fromarray(world.render()).save(out/f'trial_{i:02d}_final.png')
            row['intent_task_success']=bool(cmd==COMMANDS[t.label] and row['robot']['success'])
        rows.append(row)
        save(out/'trials.json',rows)
        print(f'{i+1}/{len(trials)} truth={LABELS[t.label]} command={cmd} intent_success={row["intent_task_success"]}',flush=True)
    executed=[r for r in rows if r['robot'] is not None]
    picks=[r for r in executed if r['robot']['kind']=='pick_place']
    intended_picks=[r for r in rows if r['expected_command']!='home']
    summary=dict(subject=artifact['subject'],threshold=threshold,seed=args.seed,n_trials=len(rows),
        accepted=len(executed),accepted_pick_place=len(picks),
        physical_pick_place_successes=sum(r['robot']['success'] for r in picks),
        physical_pick_place_success_rate=sum(r['robot']['success'] for r in picks)/len(picks) if picks else None,
        intent_task_successes=sum(r['intent_task_success'] for r in rows),
        intent_task_success_rate=sum(r['intent_task_success'] for r in rows)/len(rows),
        intended_pick_place_trials=len(intended_picks),
        correct_pick_place_successes=sum(r['intent_task_success'] for r in intended_picks),
        correct_pick_place_per_intended_trial=sum(r['intent_task_success'] for r in intended_picks)/len(intended_picks) if intended_picks else None,
        note='Fresh randomized scene per trial. Rejections count as unsuccessful. Home is reported separately from physical pick/place.')
    save(out/'summary.json',summary); print(json.dumps(summary,indent=2))

def robot_bench(args):
    from .robot import PandaWorld
    results=[]
    for seed in range(args.seeds):
        for cmd in ('red','blue','green'):
            with PandaWorld(seed=seed,perception=args.perception) as world: result=world.execute(cmd)
            results.append(dict(seed=seed,**result))
            print(seed,cmd,result['success'],flush=True)
    save(Path(args.output)/'robot_benchmark.json',dict(trials=results,n=len(results),
        successes=sum(r['success'] for r in results),success_rate=np.mean([r['success'] for r in results])))

def main():
    p=argparse.ArgumentParser(description='Real recorded EEG -> gated intent -> Panda physics')
    sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('train'); a.add_argument('--data',default='data'); a.add_argument('--subject',type=int,default=1)
    a.add_argument('--output',default='outputs/eeg'); a.add_argument('--threshold',type=float,default=.65); a.set_defaults(func=train)
    a=sub.add_parser('evaluate'); a.add_argument('--model',default='outputs/eeg/csp.joblib'); a.add_argument('--data',default='data')
    a.add_argument('--output',default='outputs/e2e'); a.add_argument('--threshold',type=float)
    a.add_argument('--limit',type=int,default=0); a.add_argument('--videos',type=int,default=0)
    a.add_argument('--perception',choices=['oracle','rgbd'],default='oracle'); a.add_argument('--seed',type=int,default=42); a.set_defaults(func=evaluate)
    a=sub.add_parser('robot-bench'); a.add_argument('--perception',choices=['oracle','rgbd'],default='oracle'); a.add_argument('--seeds',type=int,default=10); a.add_argument('--output',default='outputs/robot'); a.set_defaults(func=robot_bench)
    args=p.parse_args(); args.func(args)

if __name__=='__main__': main()
