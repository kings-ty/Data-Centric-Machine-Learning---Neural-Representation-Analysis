"""CPU-only Fruit Grad-CAM comparison for fixed seed-123 A/B/D checkpoints."""

import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision import transforms
from engine.models import build_resnet18

from engine.train import HERE, ROOT


SEED = 123
MODEL_DIRS = {
    'A linear probe': 'linear_probe_10k_seed123',
    'B full fine-tune': 'full_finetune_10k_seed123',
    'D layer4+fc': 'partial_layer4_10k_seed123',
}
IMAGE_IDS = (
    '7e5b36d21ef326d5',  # verified Fruit negative, corn positive
    '94a9d5545336339e',  # verified Fruit negative, corn positive
    '4b535c75890da71b',  # verified Fruit negative, corn positive
    '3dff873403b83fa8',  # verified Fruit negative, vegetable salad
    'bda2d76a920770df',  # verified Fruit positive, dates on palm
)
OUT = HERE / 'reports' / 'fruit_gradcam_seed123'


def model_from_checkpoint(name):
    path = HERE / 'runs' / 'phase5_seed_repeats' / MODEL_DIRS[name] / 'best.pt'
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    assert checkpoint['epoch'] == 2, (path, checkpoint['epoch'])
    assert checkpoint['config']['training']['seed'] == SEED
    model = build_resnet18(num_classes=18)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()
    return model, path


def make_cam(model, image_tensor, class_index):
    state = {}

    def capture(_module, _inputs, output):
        state['activation'] = output.detach()
        output.register_hook(lambda grad: state.__setitem__('gradient', grad.detach()))

    handle = model.layer4.register_forward_hook(capture)
    try:
        model.zero_grad(set_to_none=True)
        logits = model(image_tensor.clone().requires_grad_(True))
        logits[0, class_index].backward()
        activation = state['activation'][0]
        gradient = state['gradient'][0]
        weights = gradient.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=0))
        cam = torch.nn.functional.interpolate(cam[None, None], size=(224, 224),
                                               mode='bilinear', align_corners=False)[0, 0]
        cam = cam.detach().numpy()
        positive = float(cam.max())
        if positive > 0:
            cam /= positive
        return cam, float(torch.sigmoid(logits[0, class_index]).detach())
    finally:
        handle.remove()


def main():
    torch.set_num_threads(2)
    classes = json.loads((HERE / 'manifests' / 'selection.json').read_text())['classes']
    fruit = next(i for i, item in enumerate(classes) if item['name'] == 'Fruit')
    validation = {row['id']: row for line in (HERE / 'manifests' / 'official_validation.jsonl').open()
                  if (row := json.loads(line))['id'] in IMAGE_IDS}
    assert len(validation) == len(IMAGE_IDS)
    models = {name: model_from_checkpoint(name) for name in MODEL_DIRS}
    display_transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])
    normalize = transforms.Compose([transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406],
                                                         [0.229, 0.224, 0.225])])
    OUT.mkdir(parents=True, exist_ok=True)
    records = []
    for image_id in IMAGE_IDS:
        row = validation[image_id]
        assert row['mask'][fruit] == 1
        image_path = ROOT / 'images' / 'validation' / f'{image_id}.jpg'
        with Image.open(image_path) as source:
            image = display_transform(source.convert('RGB'))
        rgb = np.asarray(image)
        tensor = normalize(image).unsqueeze(0)
        panels = [(image, f'{image_id} | Fruit verified={row["values"][fruit]}')]
        for name, (model, checkpoint_path) in models.items():
            cam, score = make_cam(model, tensor, fruit)
            heat = np.empty_like(rgb)
            heat[:, :, 0] = 255
            heat[:, :, 1] = 0
            heat[:, :, 2] = 255
            alpha = (0.8 * cam)[:, :, None]
            overlay = np.uint8(np.clip(rgb * (1 - alpha) + heat * alpha, 0, 255))
            panels.append((Image.fromarray(overlay), f'{name} | Fruit score={score:.3f}'))
            records.append({'image_id': image_id, 'fruit_verified_label': row['values'][fruit],
                            'model': name, 'score': score, 'cam_max_after_normalization': float(cam.max()),
                            'checkpoint': str(checkpoint_path), 'image_path': str(image_path)})
        canvas = Image.new('RGB', (224 * 4, 260), 'white')
        draw = ImageDraw.Draw(canvas)
        for j, (panel, caption) in enumerate(panels):
            canvas.paste(panel, (224 * j, 0))
            draw.text((224 * j + 4, 232), caption, fill='black')
        canvas.save(OUT / f'{image_id}.png')
    with (OUT / 'scores.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps({'output_dir': str(OUT), 'images': len(IMAGE_IDS),
                      'models': list(MODEL_DIRS), 'seed': SEED, 'checkpoint_epoch': 3}))


if __name__ == '__main__':
    main()
