"""Log-domain moving averages for global contrastive gradient estimators."""
import math

import torch


def log_ema_weights(logits, sample_ids, log_state, dim, gamma, epoch, *, mean):
    """Return detached negative weights and the updated unshifted log average.

    ``log_state`` stores log(E exp(logits)), or log(sum exp(logits)) when
    ``mean`` is false. Keeping the average in log space removes the need for
    an absolute epsilon on a rescaled exponential denominator.
    """
    if not 0.0 < gamma <= 1.0:
        raise ValueError('gamma must be in (0, 1]')
    batch_size = logits.shape[0]
    if logits.ndim != 2 or logits.shape[1] != batch_size or batch_size < 2:
        raise ValueError('Global contrastive loss needs a square batch of at least two pairs')
    negative_logits = logits.detach().masked_fill(
        torch.eye(batch_size, dtype=torch.bool, device=logits.device), -torch.inf)
    log_g = torch.logsumexp(negative_logits, dim=dim)
    if mean:
        log_g = log_g - math.log(batch_size - 1)
    if epoch == 0 or gamma == 1.0:
        log_s = log_g
    else:
        previous = log_state[sample_ids].to(dtype=logits.dtype)
        log_s = torch.logaddexp(previous + math.log1p(-gamma), log_g + math.log(gamma))
    with torch.no_grad():
        log_state[sample_ids] = log_s.to(dtype=log_state.dtype)
    denominator = log_s[:, None] if dim == 1 else log_s[None, :]
    weights = torch.exp(negative_logits - denominator)
    if not torch.isfinite(log_s).all() or not torch.isfinite(weights).all():
        raise FloatingPointError('Non-finite global contrastive normalization')
    return weights, log_s
