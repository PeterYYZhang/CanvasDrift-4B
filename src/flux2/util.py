"""Load the released FLUX.2-klein-4B backbone, VAE and Qwen prompt encoder."""

import os
from pathlib import Path

import huggingface_hub
from safetensors.torch import load_file
import torch

from .autoencoder import AutoEncoder, AutoEncoderParams
from .model import Flux2, Klein4BParams
from .text_encoder import Qwen3Embedder


def checkpoint_path(variable, repository, filename):
    local = os.environ.get(variable)
    if local:
        if not Path(local).is_file():
            raise FileNotFoundError(f"{variable} does not point to a file: {local}")
        return local
    return huggingface_hub.hf_hub_download(repo_id=repository, filename=filename)


def load_flow_model(device):
    path = checkpoint_path(
        "KLEIN_4B_MODEL_PATH",
        "black-forest-labs/FLUX.2-klein-4B",
        "flux-2-klein-4b.safetensors",
    )
    with torch.device("meta"):
        model = Flux2(Klein4BParams()).to(torch.bfloat16)
    model.load_state_dict(load_file(path, device=str(device)), strict=True, assign=True)
    return model.to(device)


def load_ae(device):
    path = checkpoint_path("AE_MODEL_PATH", "black-forest-labs/FLUX.2-dev", "ae.safetensors")
    with torch.device("meta"):
        model = AutoEncoder(AutoEncoderParams())
    model.load_state_dict(load_file(path, device=str(device)), strict=True, assign=True)
    return model.to(device)


def load_text_encoder(device):
    return Qwen3Embedder(model_spec="Qwen/Qwen3-4B-FP8", device=device)
