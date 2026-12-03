"""CanvasDrift 4K generation with the distilled FLUX.2-klein-4B backbone."""

from pathlib import Path

from canvasdriftv4_clear_notweedie.config import load_config as _load_config

DEFAULT_CONFIG = Path(__file__).with_name("configs") / "flux2_4b_4k.yaml"
MODEL_NAME = "flux.2-klein-4b"


def load_config(path=None, **overrides):
    """Load the final 4K recipe or a compatible user-supplied YAML."""
    config = _load_config(path if path is not None else DEFAULT_CONFIG, **overrides)
    if config.model_name != MODEL_NAME:
        raise ValueError(f"CanvasDrift requires {MODEL_NAME}")
    return config


def make_pipeline(config=None, device="cuda", **kwargs):
    """Create the native-clock progressive pipeline."""
    from .pipeline import NativeClock1244Pipeline

    config = load_config() if config is None else config
    if config.model_name != MODEL_NAME:
        raise ValueError(f"CanvasDrift requires {MODEL_NAME}")
    return NativeClock1244Pipeline(config, device, **kwargs)


__all__ = ["DEFAULT_CONFIG", "MODEL_NAME", "load_config", "make_pipeline"]
