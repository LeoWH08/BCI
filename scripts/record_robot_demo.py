"""Presentation rollouts: scripted target and actual OpenBMI model-selected target.

No user feedback or live EEG is fabricated. The first confirmation trial is
selected by identity/order, never by its correctness. Physics/control are shared
with the evaluated PandaWorld; only the camera and annotation renderer differ.
"""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np
import joblib
import imageio.v2 as imageio
from PIL import Image,ImageDraw,ImageFont
import pybullet as pb
from eegcontrol.robot import PandaWorld
from eegcontrol.research import save

ROOT=Path(__file__).resolve().parents[1]
MEDIA=ROOT/'presentation/media'
FONT='/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
def font(size):return ImageFont.truetype(FONT,size)


class DemoWorld(PandaWorld):
    def __init__(self,mode,**kwargs):
        self.mode=mode;self.command=None;self.prob=None;self.window=None;self.result=None;self.intent_correct=None
        super().__init__(perception='rgbd',**kwargs)
    def record(self,path):
        self.writer=imageio.get_writer(str(path),fps=20,codec='libx264',quality=8,macro_block_size=16)
    def render(self):
        view=self.p.computeViewMatrixFromYawPitchRoll([.30,.06,.30],1.50,45,-30,0,2)
        proj=self.p.computeProjectionMatrixFOV(48,960/640,.03,4)
        rgba=self.p.getCameraImage(960,640,view,proj,renderer=pb.ER_TINY_RENDERER)[2]
        im=Image.new('RGB',(1280,720),'#f4f6fa');im.paste(Image.fromarray(np.asarray(rgba,dtype=np.uint8)[:,:,:3]),(0,80))
        d=ImageDraw.Draw(im);d.rectangle((0,0,1280,79),fill='#182536');d.rectangle((960,80,1280,720),fill='#ffffff')
        title='Panda pick-and-place rollout' if self.mode=='scripted' else 'Recorded EEG selects the target; the robot executes'
        d.text((22,12),title,font=font(27),fill='white')
        subtitle='Scripted target input | RGB-D localization | physics simulation' if self.mode=='scripted' else 'OpenBMI S037 | Day 2, first test trial | EEG windows replayed before motion'
        d.text((23,49),subtitle,font=font(17),fill='#c6d8ee')
        x=981
        d.text((x,101),'TARGET COMMAND',font=font(14),fill='#647185')
        color={'red':'#b93636','blue':'#285bc0',None:'#647185'}[self.command]
        d.text((x,128),(self.command.upper()+' cube') if self.command else 'Decoding EEG...',font=font(29),fill=color)
        y=185
        if self.mode=='eeg':
            desc=f'Observed window {self.window}/4' if self.window else 'Preparing replay'
            d.text((x,y),desc,font=font(17),fill='#344156');y+=35
            p=np.array([.5,.5]) if self.prob is None else self.prob
            for label,value,c in zip(['Right / RED','Left / BLUE'],p,['#b93636','#285bc0']):
                d.text((x,y),f'{label}: {value:.2f}',font=font(17),fill='#344156')
                d.rounded_rectangle((x,y+25,x+260,y+35),radius=4,fill='#e6eaf1')
                d.rounded_rectangle((x,y+25,x+max(2,260*float(value)),y+35),radius=4,fill=c);y+=55
            d.text((x,y),'Scores from the saved EEG model',font=font(13),fill='#647185');y+=35
        else:
            d.text((x,y),'No EEG input in this clip.',font=font(17),fill='#647185');y+=45
        stages=[('approach','Approach'),('descend','Align gripper'),('close','Close fingers'),('lift','Lift cube'),('transfer','Move to destination'),('lower','Lower cube'),('release','Release'),('retreat','Retreat')]
        d.text((x,y),'ROBOT EXECUTION',font=font(14),fill='#647185');y+=28
        for key,label in stages:
            active=self.stage==key
            if active:d.rounded_rectangle((x-5,y-3,1260,y+24),radius=4,fill='#e8edff')
            d.text((x+4,y),('> ' if active else '  ')+label,font=font(17),fill='#3036c9' if active else '#748092')
            y+=29
        if self.result is not None:
            status='Physical pick-and-place: PASS' if self.result['success'] else 'Physical pick-and-place: FAIL'
            d.text((x,658),status,font=font(16),fill='#167750' if self.result['success'] else '#b93636')
            if self.intent_correct is not None:
                d.text((x,684),'Intent match: '+('YES' if self.intent_correct else 'NO'),font=font(16),fill='#167750' if self.intent_correct else '#b93636')
        d.rounded_rectangle((16,671,492,708),radius=5,fill='#ffffff')
        d.text((28,679),'Yellow region = placement destination',font=font(18),fill='#344156')
        return np.asarray(im)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,default=Path('/mnt/check/wenhan/EEGcontrol'))
    a=p.parse_args();MEDIA.mkdir(parents=True,exist_ok=True)
    reports=[]
    for mode in ['scripted','eeg']:
        path=MEDIA/('robot_pick_place.mp4' if mode=='scripted' else 'eeg_to_robot_demo.mp4')
        with DemoWorld(mode,seed=37000) as w:
            w.record(path)
            if mode=='scripted':
                command='red';w.command=command;w.stage='selected';w.step(120)
                evidence=dict(input='Scripted red target; no EEG',selection_rule='Fixed command, independent of EEG')
            else:
                model_path=a.workspace/'outputs/openbmi_full/S037_train300.joblib'
                cache_path=a.workspace/'data/openbmi_full/cache/S037_day2.npz'
                model=joblib.load(model_path)
                with np.load(cache_path) as cache:windows=cache['test_X'][0].astype(float)
                scores=[]
                for j,window in enumerate(windows):
                    scores.append(model.predict_proba(window[None])[0])
                    w.prob=np.mean(scores,axis=0);w.window=j+1;w.stage='EEG replay';w.step(120)
                prediction=int(w.prob.argmax());command=['red','blue'][prediction];w.command=command
                saved=json.loads((ROOT/'outputs/openbmi_full/S037_inputs.json').read_text())
                assert np.allclose(w.prob,saved['full'][0],atol=1e-8)
                assert prediction==json.loads((ROOT/'outputs/openbmi_full/confirmation_trials.json').read_text())[0]['actions']['full_argmax']
                w.stage='selected';w.step(120)
                evidence=dict(input='Actual OpenBMI EEG windows and saved 300-trial decoder',subject=37,day=2,index=0,
                    selection_rule='First confirmation user, first test trial. No correctness filtering.',
                    window_probabilities=np.asarray(scores).tolist(),final_probabilities=w.prob.tolist(),prediction=prediction,
                    model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                    caveat='Recorded window replay before robot motion; not live EEG or feedback control.')
            Image.fromarray(w.render()).save(MEDIA/f'{mode}_poster.png')
            result=w.execute(command);w.result=result
            if mode=='eeg':
                # True labels enter evaluation only after the command and rollout.
                with np.load(cache_path) as cache:truth=int(cache['test_y'][0])
                w.intent_correct=prediction==truth;evidence.update(true_label=truth,intent_correct=w.intent_correct)
            w.step(360)
            Image.fromarray(w.render()).save(MEDIA/f'{mode}_final.png')
            reports.append(dict(mode=mode,video=path.name,command=command,evidence=evidence,robot=result,
                rendering='Custom presentation camera/labels; unchanged PandaWorld execution and physics.'))
            save(MEDIA/'robot_demo_manifest.json',reports)
            print(mode,command,'physical success',result['success'],flush=True)
    print('Saved videos and manifest:',MEDIA,flush=True)


if __name__=='__main__':main()
