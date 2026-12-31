"""Losses, extracted verbatim from the dataset notebooks.

The identical ``LogCoshLoss`` definition was copy-pasted into all four
notebooks (FORGE, FORGE PythonCWT, Greece, SAFOD); it now lives here once.
Log-cosh is smooth near zero like MSE but grows linearly for large errors,
which makes training robust to the amplitude spikes in DAS data.
"""

import math

import torch
import torch.nn.functional as F


class LogCoshLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y_prime_t, y_t):
        ey_t = y_prime_t - y_t
        return torch.mean(
            ey_t + F.softplus(-2.0 * ey_t) - torch.tensor(math.log(2.0)).to(ey_t.device)
        )


# The notebooks instantiate this once as a module-level name and call it
# inside GaussianDiffusion.train_losses / predict_losses.
log_cosh_error = LogCoshLoss()
