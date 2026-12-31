"""Patch extraction / reassembly, extracted from the notebooks.

``patchify`` cuts a 2-D DAS gather into overlapping patches for training;
with ``inv=True`` it folds predicted patches back to the original size,
dividing by the overlap count so overlapping regions are averaged.
"""

import torch
import torch.nn.functional as F


def patchify(inp, kernel_size, stride, inv=False, orig_size=None):
    if not inv:
        out = inp.unfold(0, kernel_size[0], stride[0]).unfold(1, kernel_size[1], stride[1])
        out = out.reshape(-1, kernel_size[0], kernel_size[1])
        input_ones = torch.ones_like(inp).unfold(0, kernel_size[0], stride[0]).unfold(1, kernel_size[1], stride[1])
        divisor = input_ones.reshape(-1, kernel_size[0], kernel_size[1])

        return out

    elif inv and orig_size is not None:
        out = inp.reshape(-1, kernel_size[0] * kernel_size[1])
        out = F.fold(out.transpose(0, 1), output_size=orig_size, kernel_size=kernel_size, stride=stride)[0]
        divisor = torch.ones_like(inp)
        divisor = divisor.reshape(-1, kernel_size[0] * kernel_size[1])
        divisor = F.fold(divisor.transpose(0, 1), output_size=orig_size, kernel_size=kernel_size, stride=stride)[0]

        return out / divisor
