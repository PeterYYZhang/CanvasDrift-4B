"""Command-line entry point for CanvasDrift's final FLUX.2-klein-4B recipe."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from canvasdrift_common.io import json_safe

from . import load_config, make_pipeline


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="Text prompt for the 4096 × 4096 image.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Full-size PNG destination.")
    parser.add_argument("--device", default="cuda", help="CUDA device, such as cuda:0.")
    parser.add_argument("--config", type=Path, help="Override the packaged recipe with a YAML file.")
    parser.add_argument("--print-config", action="store_true", help="Print the resolved recipe without loading weights.")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.print_config:
        print(json.dumps(json_safe(cfg.to_dict()), indent=2, allow_nan=False))
        return
    if not args.prompt or not args.prompt.strip():
        parser.error("--prompt is required for generation")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    dest = args.out or Path(cfg.logging.out_dir) / f"seed{args.seed}.png"
    if dest.suffix.lower() != ".png":
        parser.error("--out must end in .png")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("4K generation requires a CUDA GPU")

    limit = cfg.runtime.memory_limit_gib
    if limit is not None:
        total = torch.cuda.get_device_properties(device).total_memory
        if limit * 2**30 < total:
            torch.cuda.set_per_process_memory_fraction(limit * 2**30 / total, device)
    cfg.logging.out_dir = str(dest.parent)
    pipe = make_pipeline(cfg, device=device)
    pipe.progress = lambda message: print(message, flush=True)
    start = perf_counter()
    rgb = pipe.run(args.prompt, args.seed)
    elapsed = perf_counter() - start
    if rgb.shape != (3, cfg.output_size, cfg.output_size) or not torch.isfinite(rgb).all():
        raise RuntimeError("The sampler returned an invalid image")
    pixels = ((rgb.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0)
    dest.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels.numpy()).save(dest)
    metadata = {
        "prompt": args.prompt,
        "seed": args.seed,
        "resolution": [cfg.output_size, cfg.output_size],
        "seconds": elapsed,
        "config": cfg.to_dict(),
        "log": pipe.log,
    }
    dest.with_suffix(".json").write_text(
        json.dumps(json_safe(metadata), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(dest)
