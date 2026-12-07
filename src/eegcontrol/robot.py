"""CPU rigid-body manipulation. No attachments or object teleportation during actions."""
from pathlib import Path
import numpy as np
import pybullet as p
import pybullet_data
from pybullet_utils.bullet_client import BulletClient
from PIL import Image, ImageDraw

COLORS = {'red': [0.85, .12, .12, 1], 'blue': [.12, .3, .9, 1], 'green': [.1, .75, .3, 1]}

class PandaWorld:
    def __init__(self, seed=0, video=None, caption='', gui=False, eeg_context=None, perception='oracle', depth_noise=0):
        self.p = b = BulletClient(connection_mode=p.GUI if gui else p.DIRECT)
        self.writer = None
        self.ticks = 0
        self.stage = 'initializing'
        self.caption = caption
        self.eeg_context = eeg_context
        self.trace = []
        if perception not in ('oracle','rgbd'): raise ValueError(perception)
        self.perception = perception
        self.locator = None
        if video:
            import imageio.v2 as imageio
            Path(video).parent.mkdir(parents=True, exist_ok=True)
            self.writer = imageio.get_writer(str(video), fps=20, codec='libx264', quality=7)
        b.setAdditionalSearchPath(pybullet_data.getDataPath())
        b.setGravity(0, 0, -9.81)
        b.setTimeStep(1/240)
        b.setPhysicsEngineParameter(numSolverIterations=150, deterministicOverlappingPairs=1)
        plane = b.loadURDF('plane.urdf')
        b.changeVisualShape(plane,-1,textureUniqueId=-1,rgbaColor=[.82,.85,.9,1])
        self.arm = b.loadURDF('franka_panda/panda.urdf', useFixedBase=True)
        self.home = [0, -.45, 0, -2.4, 0, 2.0, .8]
        for j, q in enumerate(self.home):
            b.resetJointState(self.arm, j, q)
        for j in [9, 10]:
            b.resetJointState(self.arm, j, .04)
            b.changeDynamics(self.arm, j, lateralFriction=1.5, spinningFriction=.02)
        rng = np.random.default_rng(seed)
        self.objects = {}
        for (name, rgba), y in zip(COLORS.items(), [-.18, 0, .18]):
            pos = [float(.48+rng.uniform(-.025, .025)), float(y+rng.uniform(-.025,.025)), .025]
            col = b.createCollisionShape(p.GEOM_BOX, halfExtents=[.025]*3)
            vis = b.createVisualShape(p.GEOM_BOX, halfExtents=[.025]*3, rgbaColor=rgba)
            obj = b.createMultiBody(.06, col, vis, pos)
            b.changeDynamics(obj, -1, lateralFriction=1.2, rollingFriction=.001, spinningFriction=.002)
            self.objects[name] = obj
        self.target = np.array([.38, .36, .025])
        vis = b.createVisualShape(p.GEOM_BOX, halfExtents=[.065,.065,.001], rgbaColor=[.9,.7,.15,1])
        b.createMultiBody(0, -1, vis, [.38,.36,.001])
        self.grip = .04
        self.joints = self.home
        self.step(150)
        if perception == 'rgbd':
            from .perception import RGBDLocator
            self.locator = RGBDLocator(b,seed=seed,depth_noise=depth_noise)

    def step(self, n):
        for _ in range(n):
            self.p.setJointMotorControlArray(self.arm, list(range(7)), p.POSITION_CONTROL,
                targetPositions=self.joints, forces=[87,87,87,87,12,12,12], positionGains=[.15]*7)
            self.p.setJointMotorControlArray(self.arm, [9,10], p.POSITION_CONTROL,
                targetPositions=[self.grip]*2, forces=[35,35])
            self.p.stepSimulation()
            self.ticks += 1
            if self.writer and self.ticks % 12 == 0:
                self.writer.append_data(self.render())

    def render(self):
        b = self.p
        view = b.computeViewMatrixFromYawPitchRoll([.3,.06,.25], 1.6, 45, -30, 0, 2)
        proj = b.computeProjectionMatrixFOV(48, 960/640, .05, 4)
        rgba = b.getCameraImage(960,640,view,proj,renderer=p.ER_TINY_RENDERER)[2]
        im = Image.fromarray(np.asarray(rgba,dtype=np.uint8)[:,:,:3])
        d = ImageDraw.Draw(im)
        d.rectangle((0,0,960,64), fill=(20,25,40))
        d.text((15,10), 'EEGcontrol | RECORDED EEG + CPU PHYSICS | Panda', fill='white')
        d.text((15,30), self.caption[:130], fill=(180,220,255))
        d.text((15,47), f'Stage: {self.stage} | simulation {self.ticks/240:.1f}s | yellow = destination', fill='white')
        if self.eeg_context:
            panel = Image.new('RGB',(1280,640),(20,25,40)); panel.paste(im,(0,0))
            d = ImageDraw.Draw(panel); x0=980
            d.text((x0,25),f"RECORDED EEG / S{self.eeg_context.get('subject',1):03d}",fill='white')
            d.text((x0,48),'Cued trial, accelerated replay',fill=(180,200,220))
            d.text((x0,78),'C3 signal: causal 8-30 Hz',fill='white')
            signal = np.asarray(self.eeg_context['signal'])
            signal = signal / max(float(np.max(np.abs(signal))),1e-12)
            points=[(x0+i*275/max(1,len(signal)-1),140-float(v)*40) for i,v in enumerate(signal)]
            d.line(points,fill=(80,210,210),width=1)
            d.text((x0,190),'0 s                         4 s',fill=(180,200,220))
            d.text((x0,230),'Mean decoder probabilities',fill='white')
            for i,(name,prob) in enumerate(zip(['Left hand / RED','Right hand / BLUE','Both hands / GREEN','Both feet / HOME'],self.eeg_context['probabilities'])):
                y=260+i*60
                d.text((x0,y),f'{name}: {prob:.2f}',fill='white')
                d.rectangle((x0,y+20,x0+275*float(prob),y+35),fill=(65,150,210))
            d.text((x0,530),self.eeg_context.get('gate_description','Command gate: 2 confirmations'),fill='white')
            d.text((x0,552),f"Accepted: {self.eeg_context['command']}",fill=(120,240,170))
            d.text((x0,582),'Physics: friction grasp / no weld',fill=(180,200,220))
            im=panel
        return np.asarray(im)

    def move(self, pos, seconds=1.2):
        b = self.p
        start = np.array(b.getLinkState(self.arm,11)[4])
        end = np.array(pos)
        for i in range(max(1,int(seconds*60))):
            t = (i+1)/max(1,int(seconds*60)); t = t*t*(3-2*t)
            q = b.calculateInverseKinematics(self.arm,11, (start+(end-start)*t).tolist(),
                b.getQuaternionFromEuler([np.pi,0,0]), maxNumIterations=80, residualThreshold=1e-5)
            self.joints = q[:7]
            self.step(4)
        self.step(60)

    def position(self, color):
        return np.array(self.p.getBasePositionAndOrientation(self.objects[color])[0])

    def mark(self, name, color):
        self.stage = name
        self.trace.append(dict(stage=name, simulation_s=self.ticks/240, object_xyz=self.position(color).tolist()))

    def execute(self, command):
        if command == 'home':
            self.stage = 'home'; self.move([.4,0,.4]); self.joints = self.home; self.step(360)
            error = max(abs(self.p.getJointState(self.arm,j)[0]-q) for j,q in enumerate(self.home))
            return {'command': command, 'success': bool(error < .05), 'joint_error': float(error), 'kind': 'home', 'simulation_s': self.ticks/240}
        if command not in self.objects:
            raise ValueError('Unknown command: '+str(command))
        if self.locator is None:
            xyz = self.position(command)
            perception_info = {'source':'oracle'}
        else:
            observation = self.locator.observe(command)
            if observation is None:
                self.stage = 'reject: target not localized'
                return dict(command=command,kind='pick_place',success=False,executed=False,
                            reason='target_not_localized',perception={'source':'rgbd'},simulation_s=self.ticks/240)
            xyz = observation.xyz
            perception_info = dict(source='rgbd',estimated_xyz=xyz.tolist(),pixels=observation.pixels,spread=observation.spread)
        action_start_ticks = self.ticks
        self.grip = .04
        self.mark('approach',command); self.move([*xyz[:2], .25])
        self.mark('descend',command); self.move([*xyz[:2], .027],1.0)
        self.mark('close',command); self.grip = 0; self.step(240)
        contacts = [len(self.p.getContactPoints(self.arm,self.objects[command],linkIndexA=j)) for j in (9,10)]
        self.mark('lift',command); self.move([*xyz[:2], .28],1.5)
        lift_z = float(self.position(command)[2])
        lifted = lift_z > .15
        self.mark('transfer',command); self.move([*self.target[:2],.28],2.0)
        self.mark('lower',command); self.move([*self.target[:2],.035],1.5)
        self.mark('release',command); self.grip = .04; self.step(180)
        self.mark('retreat',command); self.move([*self.target[:2],.30]); self.step(240)
        final = self.position(command)
        speed = np.linalg.norm(self.p.getBaseVelocity(self.objects[command])[0])
        remaining_contacts = len(self.p.getContactPoints(self.arm,self.objects[command]))
        success = bool(lifted and np.linalg.norm(final[:2]-self.target[:2]) < .05
                       and .015 < final[2] < .045 and speed < .05 and remaining_contacts == 0)
        self.mark('success' if success else 'failed',command); self.step(60)
        return dict(command=command,kind='pick_place',success=success,executed=True,perception=perception_info,
                    action_simulation_s=(self.ticks-action_start_ticks)/240,lifted=bool(lifted),lift_z=lift_z,
                    finger_contacts=contacts,final_xyz=final.tolist(),target_xyz=self.target.tolist(),
                    final_speed=float(speed),remaining_robot_contacts=remaining_contacts,
                    simulation_s=self.ticks/240,trace=self.trace)

    def close(self):
        if self.writer:
            self.writer.close(); self.writer=None
        self.p.disconnect()

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
