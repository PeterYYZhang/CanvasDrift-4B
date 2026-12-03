"""Same-resolution semantic check for the coarsest proposal trajectory.

Previous admitted clean is a gate/repair reference, never shared-canvas init.
The first check uses the already computed LR1 clean prediction; no extra velocity.
"""
from copy import copy
from dataclasses import replace
from pathlib import Path
import torch
from canvasdrift_common.tiling import View
from canvasdriftv4.structure_gate import feature_admission,probe_grid
from .coarse_rejection import thresholds_for_step,repair_candidate
from .native_reference import fingerprint


@torch.no_grad()
def temporal_admit(pipe, candidate, previous, step, level):
    if previous is None or candidate.shape!=previous.shape:
        raise RuntimeError('Temporal coarse rejection requires a matching previous admitted clean')
    settings=pipe.cfg.coarse_rejection
    ordinary,centered=thresholds_for_step(settings,step)
    cfg=copy(pipe.cfg)
    cfg.local=replace(cfg.local,structure_gate=replace(cfg.local.structure_gate,
        min_cosine=ordinary,centered_min_cosine=centered))
    probe=pipe.features.local;views=[View(level,0,0,0)]
    diag={}
    with probe_grid(probe,candidate.shape[-1]//settings.cell_pool):
        a=probe.for_views(candidate[None],level,views)[0].detach()
        b=probe.for_views(previous[None],level,views)[0].detach()
        accepted,stats=feature_admission(a,b,cfg,diagnostics=diag)
    clean,weight=repair_candidate(candidate,previous,accepted,settings.feather_tokens)
    record=dict(step=step,level=level,feature_forwards=2,
        source='lr1_clean' if step==0 else 'previous_same_resolution_admitted_clean',
        min_cosine=ordinary,centered_min_cosine=centered,
        rejected_cell_fraction=float((~accepted).float().mean()),
        candidate_sha256=fingerprint(candidate),reference_sha256=fingerprint(previous),
        admitted_sha256=fingerprint(clean),**stats)
    if settings.save_diagnostics:
        folder=Path(pipe.cfg.logging.out_dir)/(getattr(pipe,'artifact_prefix','sample')+'_reject_diagnostics')
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/f'{step:02d}_level{level}_temporal.pt'
        torch.save({k:v.cpu() if isinstance(v,torch.Tensor) else v
                    for k,v in dict(diag,weight=weight).items()},path)
        record['diagnostic_path']=str(path)
    pipe.log.setdefault('temporal_coarse_rejection',[]).append(record)
    return clean
