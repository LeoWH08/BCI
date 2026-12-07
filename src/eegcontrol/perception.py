"""Calibrated RGB-D color localization without segmentation IDs or body poses."""
from dataclasses import dataclass
import numpy as np
import pybullet as p

@dataclass
class Observation:
    color: str
    xyz: np.ndarray
    pixels: int
    spread: float

class RGBDLocator:
    def __init__(self,client,seed=0,depth_noise=0):
        self.b=client; self.rng=np.random.default_rng(seed); self.depth_noise=depth_noise
        self.width=640; self.height=480; self.near=.05; self.far=3
        self.view=client.computeViewMatrix([.65,0,1.45],[.48,0,0],[0,1,0])
        self.projection=client.computeProjectionMatrixFOV(50,self.width/self.height,self.near,self.far)
    def observe(self,color):
        if color not in ('red','blue','green'): raise ValueError(color)
        _,_,rgb,depth,_=self.b.getCameraImage(self.width,self.height,self.view,self.projection,
                                             renderer=p.ER_TINY_RENDERER)
        rgb=np.asarray(rgb,dtype=float)[:,:,:3]; depth=np.asarray(depth,dtype=float)
        r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
        masks=dict(red=(r>1.7*g)&(r>1.7*b)&(r>50),
                   blue=(b>1.5*r)&(b>1.25*g)&(b>50),
                   green=(g>1.5*r)&(g>1.3*b)&(g>40))
        mask=masks[color]&(depth<.999)
        self.last_rgb=rgb.astype(np.uint8)
        self.last_mask=mask.copy()
        v,u=np.where(mask)
        if len(u)<12: return None
        d=depth[v,u]
        if self.depth_noise:
            z=self.far*self.near/(self.far-(self.far-self.near)*d)
            z=np.clip(z+self.rng.normal(0,self.depth_noise,len(z)),self.near,self.far)
            d=(self.far-self.far*self.near/z)/(self.far-self.near)
        clip=np.stack([2*(u+.5)/self.width-1,1-2*(v+.5)/self.height,2*d-1,np.ones(len(u))])
        view=np.array(self.view).reshape(4,4,order='F')
        proj=np.array(self.projection).reshape(4,4,order='F')
        world=np.linalg.inv(proj@view)@clip
        points=(world[:3]/world[3]).T
        top_z=np.percentile(points[:,2],75)
        top=points[np.abs(points[:,2]-top_z)<.008]
        if len(top)<8: return None
        center=np.median(top,axis=0); center[2]=top_z-.025
        spread=float(np.max(np.ptp(top[:,:2],axis=0)))
        # Known-size tabletop cubes; multiple blobs / invalid depth are rejected.
        if not np.isfinite(center).all() or spread>.085 or not (.3<center[0]<.65 and abs(center[1])<.45 and -.01<center[2]<.08):
            return None
        return Observation(color,center,len(u),spread)
