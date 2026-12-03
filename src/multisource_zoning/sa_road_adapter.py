"""Isolated road-feature adapter for the unchanged full SA-SetTree learner."""
from __future__ import annotations
import numpy as np
from .road_feature_tree import road_features,replay_reference_dropout


def fit_full_sa_with_roads(registry,sources,packs,sup,neural,target,queries,metrics,device,use_roads):
    from . import custom_set_tree as tree
    fd=tree._prepare_fold_tree_data(registry['seeds'],sources,neural,packs,sup,neural[target],packs[target],queries,device)
    extra={d:road_features(metrics[d],use_roads) for d in [*sources,target]}
    drops=replay_reference_dropout(registry['seeds'],sources,packs,sup)
    def append(chunk,x):
        return (np.concatenate([chunk[0],x],axis=-1),*chunk[1:])
    for d in sources:
        for key,idx in [('tr_clean',sup[d]['tr_idx']),('va_clean',sup[d]['va_idx']),('full_clean',np.arange(len(packs[d]['coords'])))]:
            fd[key][d]=append(fd[key][d],extra[d][idx])
        for seed in registry['seeds']:
            e=road_features(metrics[d],use_roads,drops[seed,d])[sup[d]['tr_idx']]
            fd['tr_censored'][seed][d]=append(fd['tr_censored'][seed][d],e)
    fd['tgt_clean_q']=append(fd['tgt_clean_q'],extra[target][queries])
    fd['tgt_clean_full']=append(fd['tgt_clean_full'],extra[target])
    original=tree.build_verified_monotone_constraints
    def extended(d_self,include_geo12=False,include_stage2=False):
        # Full SA's single call requests base-only constraints, before its Dual6
        # append. Extra road evidence is unconstrained and learned from sources.
        assert not include_geo12 and not include_stage2
        return original(d_self)+[0]*32
    tree.build_verified_monotone_constraints=extended
    try:
        return tree.fit_sa_set_tree_suite_3seeds(registry['seeds'],sources,packs,sup,neural,packs[target],neural[target],queries,fd,device)['sa_set_tree_full']
    finally:
        tree.build_verified_monotone_constraints=original
