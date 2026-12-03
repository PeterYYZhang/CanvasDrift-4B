"""Optional matched operators for independent packed-grid scale predictions.

The model's corrected_view pools normalized packed channels independently.
These drift operators use exactly that same representation. They do not claim
that pooled VAE latents equal latents encoded from a resized RGB image.
"""
from canvasdrift_common.latent_ops import _down, _repeat, _factor


class PackedBoxOperators:
    def down_state(self,x,level):
        return _down(x,_factor(level))

    def down_delta(self,x,level):
        return self.down_state(x,level)

    def up_delta(self,x,level):
        return _repeat(x,_factor(level))
