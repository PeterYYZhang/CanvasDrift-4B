"""Window candidate prediction only; migrated without historical P/F optimization."""
import time
import torch
from .canvas import crop_views
from .tiling import make_views
from .seeds import derive_gen
from .latent_ops import corrected_view
from .context import predict_context_candidates

@torch.no_grad()
def predict_candidates(self, z, t, step, prompt_emb, seed, *, prompt_by_level=None):
    cfg = self.cfg
    views, candidates, candidate_features = {}, {}, {}
    for level in range(cfg.L + 1):
        level_prompt = prompt_emb if prompt_by_level is None else prompt_by_level.get(level, prompt_emb)
        shift = derive_gen(seed, "v2", "shift", step, level, device=self.device)
        vlist = make_views(level, cfg.zoom, cfg.R, cfg.latent_cell, shift)
        x_level, model_time = corrected_view(z, level, t)
        self._report(f"  level {level}: {len(vlist)} window predictions, model t={model_time:.6f}")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        requested = cfg.candidate_context_size
        if requested is None or requested == cfg.base_res:
            # Preserve the legacy arithmetic, ordering and batch shape.
            chunks = []
            for start in range(0, len(vlist), cfg.batch_size):
                sub = vlist[start : start + cfg.batch_size]
                crops = crop_views(x_level, sub, cfg.R)
                velocity = self.den.predict_velocity(crops, model_time, level_prompt).float()
                chunks.append(crops - model_time * velocity)
            clean = torch.cat(chunks, dim=0).detach()
            context_side, context_count = cfg.R, len(vlist)
        else:
            clean, context_side, context_count = predict_context_candidates(
                x_level, model_time, vlist, cfg.R,
                "full" if requested == "full" else requested // 16,
                lambda x, t: self.den.predict_velocity(x, t, level_prompt),
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        self.log.setdefault("context_predictions", []).append({
            "step": step, "level": level, "core_views": len(vlist),
            "context_side_packed": context_side, "context_size_pixels": context_side * 16,
            "unique_predictions": context_count, "seconds": time.perf_counter() - started,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else None,
        })
        self.log["hr_context_predictions"] = self.log.get("hr_context_predictions", 0) + context_count
        self._report(f"    {context_count} context predictions at {context_side * 16}px; {len(vlist)} core candidates")
        views[level] = vlist
        candidates[level] = clean
        if cfg.pdrift.enabled or cfg.fdrift.enabled:
            candidate_features[level] = self.feat.for_views(clean, level, vlist).detach()
        self.log["hr_view_predictions"] += len(vlist)
        self.log["view_counts"][(step, level)] = len(vlist)
        self.log["model_times"][(step, level)] = model_time
    return views, candidates, candidate_features
