"""Optional PyTorch dataset: independent pose8 targets, masks and window provenance.

Window examples are for training-interface validation. Full-clip test evaluation
must reuse baselines/mask_plans.json and score each hidden point once.
"""
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .experiment import load_pairs
from .masking import make_plan, apply_mask, PATTERNS
from .preparation import window_tensors
from ..exports import write_json


def slice_sequence(sequence,start,stop):
    if not 0<=start<stop<=len(sequence.xy):raise ValueError('Window outside source')
    return replace(sequence,xy=sequence.xy[start:stop],visibility=sequence.visibility[start:stop],
                   observed=sequence.observed[start:stop],timestamps=sequence.timestamps[start:stop])


class MaskedWindowDataset(Dataset):
    """Deterministic, visible-label-only mask examples. No fitting or target-based normalization."""
    def __init__(self,manifest,windows,split,seed=5810):
        self.pairs=load_pairs(manifest)
        rows=json.loads(Path(windows).read_text(encoding='utf-8'))['windows']
        self.samples=[];self.skipped=0
        for i,row in enumerate(rows):
            if row['split']!=split:continue
            source,target,pair_split=self.pairs[row['pair_id']]
            if pair_split!=split or list(source.key)!=row['sequence_key']:
                raise ValueError('Window provenance/split mismatch')
            cut=slice_sequence(source,row['start_frame'],row['end_frame'])
            # Predeclared cyclic strata; do not replace ineligible conditions with easier ones.
            length=(5,10,20)[i%3];pattern=tuple(PATTERNS)[(i//3)%4];side=('left','right')[(i//12)%2]
            try:plan=make_plan(cut,length,pattern,side,seed+i)
            except ValueError as exc:
                if 'No eligible gap' not in str(exc):raise
                self.skipped+=1;continue
            self.samples.append((row,plan))

    def __len__(self):return len(self.samples)

    def __getitem__(self,index):
        row,plan=self.samples[index]
        source,target,_=self.pairs[row['pair_id']]
        start,stop=row['start_frame'],row['end_frame']
        source=slice_sequence(source,start,stop);target=slice_sequence(target,start,stop)
        corrupted,hidden=apply_mask(source,plan)
        x,y,valid=window_tensors(corrupted,target,0,stop-start)
        return dict(x=torch.from_numpy(x),y=torch.from_numpy(y),
            label_valid=torch.from_numpy(valid),hidden=torch.from_numpy(hidden.copy()),
            observed=torch.from_numpy(corrupted.observed.copy()),
            loss_mask=torch.from_numpy(hidden & valid),clip=source.metadata['video_id'],
            start_frame=start,end_frame=stop)


def export_tensor_examples(manifest,windows,output):
    report={}
    records={}
    for split in ('train','val','test'):
        dataset=MaskedWindowDataset(manifest,windows,split)
        records[split]=[dict(**row,mask=plan.to_dict()) for row,plan in dataset.samples]
        if not len(dataset):raise ValueError(f'No eligible {split} tensor windows')
        batch=next(iter(DataLoader(dataset,batch_size=min(32,len(dataset)),shuffle=False)))
        with (Path(output)/f'tensor_example_{split}.pt').open('xb') as stream:torch.save(batch,stream)
        report[split]=dict(eligible_windows=len(dataset),ineligible_windows=dataset.skipped,
            x_shape=list(batch['x'].shape),y_shape=list(batch['y'].shape),
            hidden_points=int(batch['hidden'].sum()),tensor_dtype=str(batch['x'].dtype))
    write_json(Path(output)/'tensor_window_masks.json',dict(training_performed=False,
        note='Interface-validation examples; official full-clip benchmark masks are separate',splits=records))
    report['torch_version']=torch.__version__
    return report
