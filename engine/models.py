import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(*, weights=None, num_classes=None):
    model = resnet18(weights=weights)
    if num_classes is not None:
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_model(config):
    torch.manual_seed(config['training'].get('seed', config['data']['seed']))
    model = build_resnet18(weights=ResNet18_Weights.IMAGENET1K_V1, num_classes=config.get("num_classes", 18))
    if config['training']['mode'] in ('linear_probe', 'partial_layer4'):
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith('fc.') or
                                     (config['training']['mode'] == 'partial_layer4' and name.startswith('layer4.')))
    return model


def set_training_mode(model, mode):
    if mode == 'linear_probe':
        model.eval()
        model.fc.train()
    elif mode == 'partial_layer4':
        model.eval()
        model.layer4.train()
        model.fc.train()
    else:
        model.train()
