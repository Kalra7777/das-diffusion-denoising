"""Shared code for self-supervised CWT-conditioned DAS diffusion denoising.

Extracted from the four dataset notebooks, where these definitions were
copy-pasted identically. The notebooks still import the model definition
and data utilities from a local ``Utils`` package that is not in this repo
yet (see README); everything that was duplicated across notebooks now
lives here.
"""

from das_diffusion.diffusion import (
    GaussianDiffusion,
    cosine_beta_schedule,
    linear_beta_schedule,
)
from das_diffusion.losses import LogCoshLoss, log_cosh_error
from das_diffusion.patches import patchify
from das_diffusion.training import lr_schedule

__all__ = [
    "GaussianDiffusion",
    "LogCoshLoss",
    "cosine_beta_schedule",
    "linear_beta_schedule",
    "log_cosh_error",
    "lr_schedule",
    "patchify",
]
