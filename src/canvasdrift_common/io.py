"""Image and JSON serialization shared by current pipelines."""
from pathlib import Path
import torch
from PIL import Image

def save_image(image: torch.Tensor, path: str | Path, preview_res: int) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    array = ((image.detach().float().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
    full = Image.fromarray(array)
    full.save(path)
    if max(full.size) > preview_res:
        preview = full.copy()
        preview.thumbnail((preview_res, preview_res), Image.Resampling.LANCZOS)
        preview.save(path.with_name(path.stem + "_preview" + path.suffix))


def json_safe(value):
    """Make tuple-keyed view logs and optional infinity settings JSON-safe."""
    import math
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value
