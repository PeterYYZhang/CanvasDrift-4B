"""Optional inference residency policies; model outputs are left untouched."""
from contextlib import contextmanager


@contextmanager
def offload_text_after_encoding(denoiser, enabled):
    if not enabled or not hasattr(denoiser, 'text_encoder'):
        yield
        return
    original = denoiser.encode_prompt

    def encode(prompt):
        # A later prompt (e.g. an empty conditioning string) may be uncached.
        if prompt not in getattr(denoiser, '_prompt_cache', {}):
            denoiser.text_encoder.to(denoiser.device)
        try:
            return original(prompt)
        finally:
            denoiser.text_encoder.to('cpu')

    denoiser.encode_prompt = encode
    try:
        yield
    finally:
        denoiser.encode_prompt = original
