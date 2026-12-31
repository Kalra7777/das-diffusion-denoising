"""Tests for the shared modules extracted from the notebooks.

Run from the repo root:  python -m pytest tests -q
(requires torch, already in requirements.txt; no data/checkpoints needed)
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from das_diffusion import (  # noqa: E402
    GaussianDiffusion,
    LogCoshLoss,
    cosine_beta_schedule,
    linear_beta_schedule,
    lr_schedule,
    patchify,
)


def test_linear_beta_schedule_shape_and_range():
    betas = linear_beta_schedule(1000)
    assert betas.shape == (1000,)
    assert torch.all(betas > 0)
    assert betas[0] < betas[-1]


def test_cosine_beta_schedule_clipped():
    betas = cosine_beta_schedule(1000)
    assert betas.shape == (1000,)
    assert float(betas.min()) >= 0.0
    assert float(betas.max()) <= 0.999


def test_gaussian_diffusion_rejects_unknown_schedule():
    with pytest.raises(ValueError):
        GaussianDiffusion(timesteps=10, beta_schedule="nope")


def test_q_sample_with_zero_noise_scales_input():
    diffusion = GaussianDiffusion(timesteps=100)
    x = torch.ones(2, 3, 4)
    t = torch.tensor([0, 50])
    out = diffusion.q_sample(x, t, noise=torch.zeros_like(x))
    expected = diffusion.sqrt_alphas_cumprod[t].float().reshape(2, 1, 1) * x
    assert torch.allclose(out, expected)


def test_log_cosh_loss_zero_for_identical_and_symmetric():
    loss = LogCoshLoss()
    y = torch.randn(4, 4)
    assert float(loss(y, y)) == pytest.approx(0.0, abs=1e-6)
    a, b = torch.randn(4, 4), torch.randn(4, 4)
    assert float(loss(a, b)) == pytest.approx(float(loss(b, a)), rel=1e-5)
    # Matches log(cosh(error)) averaged.
    expected = torch.log(torch.cosh(a - b)).mean()
    assert float(loss(a, b)) == pytest.approx(float(expected), rel=1e-5)


def test_patchify_round_trip_recovers_input():
    x = torch.randn(16, 16)
    patches = patchify(x, kernel_size=(8, 8), stride=(4, 4))
    assert patches.shape == (9, 8, 8)
    rebuilt = patchify(
        patches, kernel_size=(8, 8), stride=(4, 4), inv=True, orig_size=(16, 16)
    )
    assert torch.allclose(rebuilt, x, atol=1e-6)


def test_lr_schedule_decay_steps():
    assert lr_schedule(0) == 1e-4
    assert lr_schedule(50) == 1e-4
    assert lr_schedule(55) == 1e-4 / 2
    assert lr_schedule(70) == 1e-4 / 10
    assert lr_schedule(200) == 1e-4 / 20
    assert math.isclose(lr_schedule(10, decay_start=5), 1e-4 / 2)
