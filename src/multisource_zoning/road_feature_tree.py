"""Learnable candidate-wise road metrics with matched no-road ablation."""
from __future__ import annotations
import numpy as np


def road_features(metric, use_roads=True, dropped_schools=None):
    """32D nearest-policy / campus accessibility and within-query margins.

Exemplar censoring removes school support without dropping campus coordinates.
No labels are accepted by this function. Both ablation arms have equal width.
"""
    n,s = len(metric["site_ids"]),len(metric["school_ids"])
    campus_mask=metric["campus_mask"]
    features=[]
    for pathway in ("direct","graph"):
        for channel in ("plain","road"):
            name=pathway+"_"+(channel if use_roads else "plain")
            for is_campus in (False,True):
                d=np.full((n,s),1e6,dtype=np.float32)
                for si in range(s):
                    selected=(metric["labels"][:,si]>0)&(campus_mask==is_campus)
                    if selected.any():
                        d[:,si]=np.minimum(np.min(metric[name][:,selected],axis=1),1e6)
                if not is_campus and dropped_schools is not None:
                    d=np.where(dropped_schools,1e6,d)
                covered=d < 1e6
                nearest=np.min(d,axis=1,keepdims=True)
                features.extend([np.minimum(np.log1p(d/300.),8.),np.exp(-d/800.),
                                 np.clip((d-nearest)/1000.,0,8),covered.astype(np.float32)])
    return np.stack(features,axis=-1).astype(np.float32)


def replay_reference_dropout(seeds,sources,packs,sup):
    """Replay the 256-query augmentation chunks used by base feature extraction."""
    result={}
    for seed in seeds:
        rng=np.random.default_rng(int(seed)+303)
        for d in sources:
            idx=sup[d]["tr_idx"]
            mask=np.zeros((len(packs[d]["site_ids"]),len(packs[d]["school_ids"])),dtype=bool)
            for lo in range(0,len(idx),256):
                if rng.random()<.55:
                    dropped=rng.random(mask.shape[1])<.30
                    mask[idx[lo:lo+256]]=dropped
            result[seed,d]=mask
    return result
