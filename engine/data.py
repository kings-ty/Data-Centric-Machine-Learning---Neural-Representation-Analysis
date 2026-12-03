"""Open Images manifest ordering, masked samples and preprocessing."""
import os
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

HERE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get('OI_DATA_ROOT', HERE / 'local_data')).expanduser().resolve()
NCLASS = 18


class Images(Dataset):
    def __init__(self, path, train, limit=None, rows=None, mask_overlay=None):
        self.rows = rows if rows is not None else [json.loads(line) for line in path.open()]
        if limit:
            self.rows = self.rows[:limit]
        expected_split = 'train' if train else 'validation'
        if rows is not None:
            assert all(row['split'] == expected_split for row in self.rows)
        self.mask_override = None
        if mask_overlay is not None:
            assert train, 'Mask overlays are for training only'
            with np.load(mask_overlay, allow_pickle=False) as overlay:
                class_ids = [c['id'] for c in json.loads((HERE / 'manifests/selection.json').read_text())['classes']]
                assert overlay['class_ids'].tolist() == class_ids
                assert str(overlay['source_manifest_sha256'].item()) == hashlib.sha256(path.read_bytes()).hexdigest()
                image_ids = overlay['image_ids'].tolist()
                assert len(image_ids) == len(set(image_ids)) == len(self.rows)
                index = {image_id: i for i, image_id in enumerate(image_ids)}
                assert set(index) == {r['id'] for r in self.rows}
                masks = overlay['masks']
                assert masks.shape == (len(self.rows), NCLASS) and np.isin(masks, [0, 1]).all()
                masks = masks[[index[r['id']] for r in self.rows]].copy()
                assert (masks <= np.asarray([r['mask'] for r in self.rows])).all()
                self.mask_override = masks
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224) if train else transforms.Resize(256),
            transforms.RandomHorizontalFlip() if train else transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(ROOT / 'images' / row['split'] / f"{row['id']}.jpg") as image:
            image = self.transform(image.convert('RGB'))
        mask = row['mask'] if self.mask_override is None else self.mask_override[index]
        return image, torch.tensor(row['values'], dtype=torch.float32), torch.tensor(mask, dtype=torch.float32)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def manifest_rows(path):
    return [json.loads(line) for line in path.open()]


def ordered_training_rows(rows, seed):
    def key(row):
        digest = hashlib.blake2b(f"{seed}:{row['id']}".encode(), digest_size=8).digest()
        return digest, row['id']
    return sorted(rows, key=key)


def ids_sha256(rows):
    return hashlib.sha256(''.join(row['id'] + '\n' for row in rows).encode()).hexdigest()


def coverage(rows, classes):
    values = np.asarray([row['values'] for row in rows], dtype=np.int8)
    masks = np.asarray([row['mask'] for row in rows], dtype=np.int8)
    positives = (values * masks).sum(axis=0)
    negatives = ((1 - values) * masks).sum(axis=0)
    observed_positives = (values * masks).astype(np.int64)
    cooccurrence = observed_positives.T @ observed_positives
    return {'per_class': [{'id': item['id'], 'name': item['name'],
                            'positive': int(positives[i]), 'negative': int(negatives[i]),
                            'unknown': int(len(rows) - positives[i] - negatives[i])}
                           for i, item in enumerate(classes)],
            'positive_cooccurrence': cooccurrence.astype(int).tolist()}
