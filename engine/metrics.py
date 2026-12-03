import numpy as np
from sklearn.metrics import average_precision_score


def masked_average_precision(scores, labels, masks, names, min_support=10, *, min_positive=None, min_negative=None):
    min_positive = min_support if min_positive is None else min_positive
    min_negative = min_support if min_negative is None else min_negative
    if min_positive < 1 or min_negative < 1:
        raise ValueError("AP requires positive and negative support thresholds >= 1")
    metrics = []
    for i, name in enumerate(names):
        valid = masks[:, i] == 1
        positives = int(labels[valid, i].sum())
        negatives = int(valid.sum()) - positives
        supported = positives >= min_positive and negatives >= min_negative
        metrics.append({'class': name, 'positive': positives, 'negative': negatives,
                        'unknown': int((~valid).sum()), 'coverage': float(valid.mean()),
                        'average_precision': float(average_precision_score(labels[valid, i], scores[valid, i])) if supported else None,
                        'support_status': 'supported' if supported else 'insufficient_verified_positive_or_negative'})
    aps = [item['average_precision'] for item in metrics if item['average_precision'] is not None]
    return {'masked_map': float(np.mean(aps)) if aps else None,
            'supported_class_count': len(aps), 'per_class': metrics}
