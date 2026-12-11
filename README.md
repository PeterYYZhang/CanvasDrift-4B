# CanvasDrift

**Ultra-High-Resolution Generation with Few-Step Diffusion Models via Cross-Scale Self-Verification**

[Project page](https://peteryyzhang.github.io/CanvasDrift-Page/) · [Paper explainer](https://peteryyzhang.github.io/CanvasDrift-Page/#video) · [4B configuration](src/canvasdrift/configs/flux2_4b_4k.yaml)

This release generates 4096 × 4096 images with the distilled FLUX.2 [klein] 4B backbone. It starts at 1K, grows to 2K, then runs two intervals at 4K. Local attention proposes detail at each resolution. The model's own features check fine proposals against coarser proposals using raw and centered similarity. Accepted proposals supply cross-scale corrections to the shared latent canvas.

## Architecture

![CanvasDrift starts at 1K, advances through 2K and two 4K intervals, and decodes once. Each multiscale interval proposes coarse-to-fine detail, verifies and repairs inconsistent regions, and coordinates the shared canvas update.](docs/assets/architecture.png)

| Component | Implementation |
| --- | --- |
| Native-time sampling and progressive resolution | [4B pipeline](src/canvasdrift/pipeline.py) |
| Local-attention proposals | [Attention](src/canvasdrift/attention.py) |
| Feature verification and coarse-guided repair | [Verification](src/canvasdrift/verification.py) |
| Latent lifting and cross-scale corrections | [Latent operations](src/canvasdrift/latent.py) |
| Complete final VAE decode | [Decoder memory policy](src/canvasdrift/decode.py) |

[View the paper's method figure](docs/assets/method.webp).

## Demos

<p align="center">
  <a href="https://peteryyzhang.github.io/CanvasDrift-Page/#demo-peony"><img src="docs/assets/peony.webp" width="185" alt="Fresh peonies at a market stall"></a>
  <a href="https://peteryyzhang.github.io/CanvasDrift-Page/#demo-alpine"><img src="docs/assets/alpine.webp" width="185" alt="Swiss alpine village"></a>
  <a href="https://peteryyzhang.github.io/CanvasDrift-Page/#demo-spacecraft"><img src="docs/assets/spacecraft.webp" width="185" alt="Abandoned spacecraft in a forest"></a>
  <a href="https://peteryyzhang.github.io/CanvasDrift-Page/#demo-neon"><img src="docs/assets/neon.webp" width="185" alt="Stylized neon portrait"></a>
</p>

[Browse the 4K gallery with prompts and seeds](https://peteryyzhang.github.io/CanvasDrift-Page/#results).

### Paper explainer

[![Watch the CanvasDrift paper explainer](docs/assets/paper-explainer-poster.webp)](https://peteryyzhang.github.io/CanvasDrift-Page/#video)

See how CanvasDrift checks its own proposals, repairs structural conflicts, and coordinates the shared canvas. The walkthrough has English narration and English and Chinese subtitles. [Watch the explanation](https://peteryyzhang.github.io/CanvasDrift-Page/#video).

## Install

Use Python 3.10–3.12 and a CUDA device compatible with PyTorch FlexAttention and the upstream FP8 Qwen text encoder. The reference 4K experiments used NVIDIA RTX PRO 6000 GPUs. Choose the CUDA wheel appropriate for your driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
```

The first run downloads FLUX.2-klein-4B and Qwen3-4B-FP8 from Hugging Face. It also requires the original FLUX.2 `ae.safetensors`. If Hugging Face requests access to the upstream autoencoder, authenticate with `hf auth login` or use an existing local copy. Local FLUX and VAE files can be selected through `KLEIN_4B_MODEL_PATH` and `AE_MODEL_PATH`. The text encoder uses the Hugging Face model cache.

- [FLUX.2-klein-4B model card](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)
- [Black Forest Labs instructions for the original autoencoder](https://github.com/black-forest-labs/flux2#flux2-autoencoder)
- [Qwen3-4B-FP8 model card](https://huggingface.co/Qwen/Qwen3-4B-FP8)

## Generate a 4K image

```bash
canvasdrift \
  --prompt "An open-air flower market in a sunlit stone courtyard, buckets of peonies and ranunculus, documentary photograph, visible petal texture" \
  --seed 42 \
  --out outputs/flower_market.png
```

The CLI saves a full-size PNG and a JSON record with the seed, effective configuration, and sampling logs. Use `canvasdrift --print-config` to inspect the recipe without accessing a model or GPU.

```python
from canvasdrift import load_config, make_pipeline

pipe = make_pipeline(load_config(), device="cuda")
rgb = pipe.run("A sunlit courtyard flower market", seed=42)  # [3, 4096, 4096], [-1, 1]
```

The [release recipe](src/canvasdrift/configs/flux2_4b_4k.yaml) uses the native shared time knots, a 48-token local-attention radius, and the per-interval raw/centered thresholds `0.97/0.40`, `0.95/0.25`, and `0.90/0.20`. It runs one native prediction and eight scale proposals across four denoising intervals. Each interval updates the noisy canvas through one cross-scale recurrence. The pipeline decodes once at the end.

All inference settings are in this single YAML. The main options are `attention.radius`, `verification.raw_thresholds`, `verification.centered_thresholds`, and `coordination.coarse_weight`. Use `--config path/to/config.yaml` to load your own settings.

```text
src/
  canvasdrift/
    config.py          # Final 4B inference settings
    pipeline.py        # 1K → 2K → 4K → 4K sampling
    attention.py       # Local attention and token ordering
    verification.py    # Model features, acceptance, and repair
    latent.py          # Noise completion and canvas updates
    scale_ops.py       # Smooth physical-grid scale operators
    rope.py            # Spatial position encoding
    denoiser.py        # Frozen backbone and prompt embeddings
    decode.py          # Complete final decode with bounded memory
    cli.py             # Command-line entry point
    configs/
      flux2_4b_4k.yaml
  flux2/               # FLUX.2 backbone, VAE, schedule, and Qwen encoder
```

## License

CanvasDrift code and included FLUX.2 inference sources are released under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Weights are downloaded separately under the terms of their model cards.
