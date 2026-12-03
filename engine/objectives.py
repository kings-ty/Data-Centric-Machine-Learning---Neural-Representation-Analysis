from torch.nn import functional as F


def masked_bce_sum(logits, targets, mask):
    if logits.shape != targets.shape or targets.shape != mask.shape:
        raise ValueError('logits, targets and mask must have equal shapes')
    losses = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
    return (losses * mask).sum()


def masked_bce_loss(logits, targets, mask):
    return masked_bce_sum(logits, targets, mask) / mask.sum().clamp_min(1)
