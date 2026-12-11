"""CanvasDrift inference with the distilled FLUX.2-klein-4B backbone."""

from .config import DEFAULT_CONFIG, MODEL_NAME, Config, load_config


def make_pipeline(config=None, device="cuda", **kwargs):
    from .pipeline import CanvasDriftPipeline

    return CanvasDriftPipeline(load_config() if config is None else config, device, **kwargs)


__all__ = ["DEFAULT_CONFIG", "MODEL_NAME", "Config", "load_config", "make_pipeline"]
