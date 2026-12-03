"""Validate portable YAML settings against historical input fingerprints on CPU."""
import hashlib
import json
from functools import lru_cache

from engine.data import HERE, ids_sha256, manifest_rows, ordered_training_rows
from engine.train import read_config


@lru_cache(maxsize=None)
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def cohort_digest(path, seed, size):
    return ids_sha256(ordered_training_rows(manifest_rows(path),seed)[:size])


def main():
    files = sorted((HERE/'configs').rglob('*.yaml'))
    for path in files:
        cfg = read_config(path)
        data = cfg['data']
        checks = json.loads((HERE/cfg['preflight_report']).read_text())
        expected = checks['configs'][cfg['experiment']]
        train = HERE/data['train_manifest']
        assert checks['passed'] and digest(train) == expected['train_manifest_sha256'], path
        assert digest(HERE/data['val_manifest']) == expected['validation_manifest_sha256'], path
        assert cohort_digest(train,data['seed'],data['subset_size']) == expected['train_ids_sha256'], path
        if 'mask_overlay' in data:
            assert digest(HERE/data['mask_overlay']) == expected['mask_overlay_sha256'], path
    print(f'PASS: {len(files)} configurations, manifest bytes, selected IDs and overlay fingerprints')


if __name__ == '__main__':
    main()
