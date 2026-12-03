"""Optimizer construction shared by training, resume and CPU preflights."""
import math

import torch


def build_optimizer(model, training):
    if training.get('optimizer', 'AdamW') != 'AdamW':
        raise ValueError(f"Unsupported optimizer: {training['optimizer']}")
    lr = training['learning_rate']
    decay = training['weight_decay']
    keys = ('backbone_learning_rate', 'head_learning_rate')
    if not any(key in training for key in keys):
        # The legacy group and parameter ordering are part of the resume format.
        return torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                 lr=lr, weight_decay=decay)
    if not all(key in training for key in keys):
        raise ValueError('Specify both backbone_learning_rate and head_learning_rate')
    head = set(model.fc.parameters())
    backbone_params, head_params = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            group = head_params if parameter in head else backbone_params
            group.append(parameter)
    groups = []
    for parameters, name, key in zip((backbone_params, head_params), ('backbone', 'head'), keys):
        rate = training[key]
        if not isinstance(rate, (float, int)) or isinstance(rate, bool) or not math.isfinite(rate) or rate < 0:
            raise ValueError(f'{key} must be a finite nonnegative number')
        if parameters:
            groups.append({'params': parameters, 'name': name, 'lr': rate})
    return torch.optim.AdamW(groups, lr=lr, weight_decay=decay)
