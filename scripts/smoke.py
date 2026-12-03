"""Offline CPU smoke for the portfolio engine. No pretrained download."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from engine import data
from engine.models import build_resnet18, set_training_mode
from engine.objectives import masked_bce_loss
from engine.optim import build_optimizer
from engine.train import evaluate
from PIL import Image
from torch.utils.data import DataLoader


def main():
    torch.set_num_threads(1)
    torch.manual_seed(123)
    with tempfile.TemporaryDirectory() as tmp:
        data.ROOT = Path(tmp)
        folder = data.ROOT/'images/validation'
        folder.mkdir(parents=True)
        rows = []
        for i in range(2):
            key = f'{i:016x}'
            Image.new('RGB',(240,260),(30+160*i,60,70)).save(folder/(key+'.jpg'))
            rows.append(dict(id=key,split='validation',values=[i]+[0]*17,mask=[1]+[0]*17))
        loader = DataLoader(data.Images(Path('unused'),False,rows=rows),batch_size=2)
        model = build_resnet18(num_classes=18)
        for name,p in model.named_parameters():
            p.requires_grad_(name.startswith('fc.'))
        set_training_mode(model,'linear_probe')
        old = model.fc.weight.detach().clone()
        optimizer = build_optimizer(model,{'learning_rate':0.001,'weight_decay':0.01})
        x,y,m = next(iter(loader))
        assert x.shape == (2,3,224,224)
        logits = model(x)
        logits.retain_grad()
        loss = masked_bce_loss(logits,y,m)
        loss.backward()
        assert torch.isfinite(loss) and torch.count_nonzero(logits.grad[:,1:]) == 0
        optimizer.step()
        assert not torch.equal(model.fc.weight,old)
        scores = evaluate(model,loader,'cpu',[str(i) for i in range(18)],min_positive=1,min_negative=1)
        assert scores['supported_class_count']==1 and np.isfinite(scores['masked_map'])
    print('PASS: decode, preprocessing, 18 logits, masked gradients, update and masked AP')


if __name__ == '__main__':
    main()
