"""Strict same-resolution conditional repair, with the coarse view only a gate.

An unresolved candidate is diagnostic evidence, never a coarse-filled target.
There is no per-cell best-of-attempts union and no post-hoc feather blending.
"""
from copy import copy
from dataclasses import replace
from pathlib import Path

import torch

from canvasdrift_common.tiling import View
from canvasdriftv4.structure_gate import feature_admission, probe_grid
from .coarse_rejection import thresholds_for_step
from .masked_repair import repair_mask


class RepairRejected(RuntimeError):
    """Bounded repair did not pass; no sampled output may be published as valid."""


@torch.no_grad()
def admit_with_repair(pipe, cleans, step, repair_predictor):
    cfg = pipe.cfg
    settings = cfg.coarse_rejection
    last = max(cleans)
    if set(cleans) != set(range(last + 1)):
        raise ValueError('Repair requires contiguous proposal levels')
    if last == 0:
        return dict(cleans)
    if repair_predictor is None:
        raise ValueError('Masked repair requires a conditional prediction callback')
    threshold, centered = thresholds_for_step(settings, step)
    reference = cleans[last].detach()
    side = reference.shape[-1]
    if side % settings.cell_pool:
        raise ValueError('Repair probe cell_pool must divide coarse side')
    gate_cfg = copy(cfg)
    gate_cfg.local = replace(cfg.local, structure_gate=replace(
        cfg.local.structure_gate, min_cosine=threshold, centered_min_cosine=centered))
    probe = pipe.features.local
    views = [View(last, 0, 0, 0)]
    result = dict(cleans)
    stage_record = dict(step=step, levels=[], extra_velocity_predictions=0,
                        mechanism='masked_conditional_repair', coarse_fallback_applied=False)
    # Register before predictions so failures retain the full admission history.
    pipe.log.setdefault('coarse_rejection', []).append(stage_record)
    with probe_grid(probe, side // settings.cell_pool):
        reference_features = probe.for_views(reference[None], last, views)[0].detach()
        for level in range(last):
            def measure(clean):
                low = pipe.ops.down_state(clean, last - level)
                features = probe.for_views(low[None], last, views)[0].detach()
                return feature_admission(features, reference_features, gate_cfg)

            original = cleans[level].detach().float()
            selected = original
            accepted, stats = measure(selected)
            initial_accepted = accepted.clone()
            record = dict(level=level, reference_level=last,
                          reference_source='current_independent_coarse_prediction',
                          min_cosine=threshold, centered_min_cosine=centered,
                          initial_rejected_cell_fraction=float((~accepted).float().mean()),
                          attempts=[], fallback=None, coarse_fallback_applied=False)
            stage_record['levels'].append(record)
            for attempt in range(1, settings.repair_max_attempts + 1):
                if bool(accepted.all()):
                    break
                mask = repair_mask(accepted, selected.shape[-2:], settings.repair_dilate_cells)
                before = selected
                before_accepted = accepted
                if bool(mask.all()):
                    prediction = dict(velocity_predictions=0, failure='no_accepted_context',
                                      mask_fraction=1.)
                    repaired = selected
                    new_accepted, new_stats = accepted, stats
                else:
                    repaired, prediction = repair_predictor(level, selected, mask, attempt)
                    if repaired.shape != selected.shape or not torch.isfinite(repaired).all():
                        raise RuntimeError('Invalid masked repair output')
                    repaired = repaired.detach().float()
                    if not torch.equal(repaired[:, ~mask], selected[:, ~mask]):
                        raise RuntimeError('Repair modified the known exterior')
                    new_accepted, new_stats = measure(repaired)
                calls = prediction['velocity_predictions']
                stage_record['extra_velocity_predictions'] += calls
                attempt_record = dict(attempt=attempt, prediction=prediction,
                    rejected_cell_fraction=float((~new_accepted).float().mean()),
                    rescued_cell_fraction=float(((~before_accepted) & new_accepted).float().mean()),
                    newly_rejected_cell_fraction=float((before_accepted & (~new_accepted)).float().mean()),
                    **new_stats)
                if settings.repair_save_diagnostics:
                    folder = Path(cfg.logging.out_dir) / (getattr(pipe, 'artifact_prefix', 'sample') + '_repair')
                    folder.mkdir(parents=True, exist_ok=True)
                    path = folder / f'{step:02d}_level{level}_attempt{attempt}.pt'
                    torch.save(dict(version=1, step=step, level=level, attempt=attempt,
                        raw=original.cpu(), before=before.cpu(), repaired=repaired.cpu(),
                        reference=reference.cpu(), repair_mask=mask.cpu(),
                        accepted_before=before_accepted.cpu(), accepted_after=new_accepted.cpu(),
                        initial_accepted=initial_accepted.cpu(), prediction=prediction), path)
                    attempt_record['diagnostic_path'] = str(path)
                record['attempts'].append(attempt_record)
                # Continue a single whole repaired image, never a union of cells
                # from different attempts. Subsequent attempts expand its own mask.
                selected, accepted, stats = repaired, new_accepted, new_stats
                if prediction.get('failure'):
                    break
            record.update(rejected_cell_fraction=float((~accepted).float().mean()),
                          admitted=bool(accepted.all()), **stats)
            pipe._report(f'  masked repair step {step} scale {level}: '
                         f'{record["initial_rejected_cell_fraction"]:.3%} -> '
                         f'{record["rejected_cell_fraction"]:.3%} rejected')
            if not record['admitted']:
                pipe.log.setdefault('repair_failures', []).append(dict(step=step, level=level,
                    reason='unresolved_semantic_rejection',
                    rejected_cell_fraction=record['rejected_cell_fraction']))
                raise RepairRejected(f'Masked repair failed at step {step}, level {level}: '
                                     f'{record["rejected_cell_fraction"]:.3%} cells rejected; no fallback')
            result[level] = selected
    return result
