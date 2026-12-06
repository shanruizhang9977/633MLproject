"""Schedules for the SogCLR moving-average parameter."""

import math


def gamma_for_epoch(initial, final, epoch, total_epochs, schedule):
    """Return the SogCLR gamma for a zero-indexed training epoch.

    ``fixed`` preserves the original implementation. ``cosine`` starts at
    ``initial`` and reaches ``final`` on the last training epoch.
    """
    if not 0.0 < initial <= 1.0 or not 0.0 < final <= 1.0:
        raise ValueError('gamma values must be in (0, 1]')
    if total_epochs < 1 or not 0 <= epoch < total_epochs:
        raise ValueError('epoch must be within the training schedule')
    if schedule == 'fixed':
        return initial
    if schedule == 'cosine':
        if total_epochs == 1:
            return initial
        progress = epoch / (total_epochs - 1)
        return final + 0.5 * (initial - final) * (1.0 + math.cos(math.pi * progress))
    raise ValueError(f'Unknown gamma schedule: {schedule}')
