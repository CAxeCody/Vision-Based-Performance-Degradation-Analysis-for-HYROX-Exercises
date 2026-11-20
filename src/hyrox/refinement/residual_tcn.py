"""Observation-preserving residual TCN over the existing linear baseline.

Input construction accepts ONLY a corrupted source. Labels are a separate loss
argument. Missing points without two interpolation endpoints remain unavailable.
"""
from dataclasses import dataclass,replace
import numpy as np
import torch
from torch import nn
from .data import assert_aligned
from .baselines import recover,derived_pose
from .tcn import SWAP

CHANNELS=('observed_x','observed_y','linear_x','linear_y','visibility',
          'observed','missing','linear_available','visibility_known')


class ResidualTCN(nn.Module):
    def __init__(self,hidden=64):
        super().__init__()
        layers=[]
        for i,d in enumerate((1,2,4,8,16)):
            layers += [nn.Conv1d(8*len(CHANNELS) if i==0 else hidden,hidden,3,padding=d,dilation=d),
                       nn.ReLU(),nn.Dropout(.1)]
        self.temporal=nn.Sequential(*layers)
        self.output=nn.Conv1d(hidden,16,1)
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,x):
        if x.ndim!=4 or x.shape[1:]!=(63,8,len(CHANNELS)):
            raise ValueError('Expected [B,63,8,9] residual input')
        return self.output(self.temporal(x.flatten(2).transpose(1,2))).transpose(1,2).reshape(-1,63,8,2)


@dataclass
class ResidualInput:
    source: object
    linear: object
    x: torch.Tensor
    can_correct: np.ndarray
    unsupported: np.ndarray
    norm: dict


def cut_sequence(sequence,start,stop):
    if not 0<=start<stop<=len(sequence.xy):raise ValueError('Invalid context boundaries')
    return replace(sequence,xy=sequence.xy[start:stop],visibility=sequence.visibility[start:stop],
                   observed=sequence.observed[start:stop],timestamps=sequence.timestamps[start:stop])


def normalize(xy,sequence,norm):
    meta=sequence.metadata
    return ((xy-[meta['width']/2,meta['height']/2])/max(meta['width'],meta['height'])-norm['mean'])/norm['scale']


def pack_input(corrupted,norm):
    """No reference argument: linear fill sees only observed endpoints in this context."""
    if not 0<len(corrupted.xy)<=63:raise ValueError('Residual context must contain 1..63 frames')
    if not np.isfinite(norm['scale']) or norm['scale']<=0:raise ValueError('Invalid normalization scale')
    linear=recover(corrupted,'linear')
    observed=corrupted.observed;available=linear.available
    known=observed & np.isfinite(corrupted.visibility)
    x=np.concatenate([np.where(observed[...,None],normalize(corrupted.xy,corrupted,norm),0),
        np.where(available[...,None],normalize(linear.xy,corrupted,norm),0),
        np.where(known,corrupted.visibility,0)[...,None],observed[...,None],(~observed)[...,None],
        available[...,None],known[...,None]],axis=-1)
    x=np.pad(x,((0,63-len(x)),(0,0),(0,0))).astype(np.float32)
    if not np.isfinite(x).all():raise ValueError('Nonfinite residual input')
    return ResidualInput(corrupted,linear,torch.from_numpy(x),available & ~observed,
                         ~available & ~observed,dict(norm))


def loss_target(packed,target,hidden):
    assert_aligned(packed.source,target)
    hidden=np.asarray(hidden)
    if hidden.dtype!=bool or hidden.shape!=target.observed.shape:raise ValueError('Boolean artificial mask required')
    if (hidden & packed.source.observed).any():raise ValueError('Hidden input still observed')
    valid=hidden & target.observed & packed.can_correct
    residual=(target.xy-packed.linear.xy)/(packed.norm['scale']*max(target.metadata['width'],target.metadata['height']))
    residual=np.where(valid[...,None],residual,0)
    n=len(target.xy)
    return (torch.from_numpy(np.pad(residual,((0,63-n),(0,0),(0,0))).astype(np.float32)),
            torch.from_numpy(np.pad(valid,((0,63-n),(0,0)))))


def masked_loss(delta,target,valid):
    if not valid.any():raise ValueError('No valid interpolatable artificial-gap labels')
    return (delta-target).square().mean(-1)[valid].mean()


def combine(packed,delta,alpha=1.):
    """Return separate RefinedPose and point provenance; never modify raw observations."""
    delta=np.asarray(delta,dtype=float)
    n=len(packed.source.xy)
    if delta.shape!=(63,8,2) or not np.isfinite(delta).all() or not np.isfinite(alpha) or not 0<=alpha<=1:
        raise ValueError('Finite [63,8,2] residual and alpha in [0,1] required')
    delta_px=alpha*delta[:n]*packed.norm['scale']*max(packed.source.metadata['width'],packed.source.metadata['height'])
    xy=packed.linear.xy.copy();mask=packed.can_correct
    xy[mask]+=delta_px[mask]
    # Pixel-space addition avoids round-trip drift when residual or alpha is zero.
    xy[packed.source.observed]=packed.source.xy[packed.source.observed]
    result=derived_pose(packed.source,xy,'residual_tcn','model')
    provenance=np.zeros(mask.shape,np.uint8)
    provenance[packed.source.observed]=1
    provenance[mask]=2
    applied=mask & np.any(delta_px!=0,axis=-1)
    provenance[applied]=3
    return result,provenance


def augment_pair(source,target,hidden,augmentation):
    """Apply the same affine transform/permutation; no target enters input construction."""
    def transform(sequence):
        meta=sequence.metadata;size=max(meta['width'],meta['height']);center=np.array([meta['width']/2,meta['height']/2])
        xy=(sequence.xy-center)/size;vis=sequence.visibility;obs=sequence.observed
        if augmentation['flip']:
            xy=xy[:,SWAP].copy();xy[...,0]*=-1;vis=vis[:,SWAP];obs=obs[:,SWAP]
        xy=(xy*augmentation['scale']+augmentation['translation'])*size+center
        return replace(sequence,xy=xy,visibility=vis,observed=obs)
    return transform(source),transform(target),hidden[:,SWAP] if augmentation['flip'] else hidden.copy()
