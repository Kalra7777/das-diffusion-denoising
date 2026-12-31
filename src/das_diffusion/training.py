"""Training helpers, extracted from the notebooks.

The notebook version of ``lr_schedule`` read a notebook-global ``A = 50``
(the epoch at which decay starts). That constant is now an explicit
parameter with the same default, so behaviour is unchanged.
"""


def lr_schedule(epoch, decay_start=50, initial_lr=1e-4):
    if epoch <= decay_start:
        lr = initial_lr
    elif epoch <= decay_start + 10:
        lr = initial_lr / 2
    elif epoch <= decay_start + 30:
        lr = initial_lr / 10
    else:
        lr = initial_lr / 20

    return lr
